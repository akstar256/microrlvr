import Darwin
import Foundation
import Metal
import MicroRLVRCore
import MicroRLVRMetal
import Observation
import os
import Testing

struct StabilizationTests {
  @Test @MainActor func `Parses status NDJSON events and updates session statusMessage lifecycle`() {
    let raw = #"{"event":"status","phase":"sampling","step":0,"rollout":1,"group_size":4,"message":"Step 0 · Sampling rollout 1/4…"}"#
    let event = TelemetryNDJSONParser.parseLine(Data(raw.utf8))
    #expect(event == .status(phase: "sampling", message: "Step 0 · Sampling rollout 1/4…"))

    let store = RLVRSessionStore()
    store.resetForNewRun()
    #expect(store.statusMessage == "Starting training process…")

    if let event {
      store.applyBatch(events: [event])
    }
    #expect(store.statusMessage == "Step 0 · Sampling rollout 1/4…")

    let tel = StepTelemetry(
      step: 0,
      timestampISO8601: "2026-12-20T12:00:00Z",
      loss: 0.2,
      meanReward: 0.5,
      passRate: 0.5,
      klDivergence: 0.01,
      meanEntropy: 1.0,
      clipFraction: 0.02,
      meanCorrectLength: 32,
      meanIncorrectLength: 40,
      zeroAdvantageSkipped: 0,
      peakMemoryBytes: 2_000_000_000
    )
    store.applyBatch(events: [.step(telemetry: tel, rollouts: [])])
    #expect(store.statusMessage == nil)

    store.applyBatch(events: [.status(phase: "verifying", message: "Verifying…")])
    #expect(store.statusMessage == "Verifying…")
    store.applyBatch(events: [.completed(totalSteps: 1, checkpointPath: nil)])
    #expect(store.statusMessage == nil)
  }

  @Test @MainActor func `Orchestrator start pause resume stop terminates cleanly under 2s with no orphan`() async throws {
    let store = RLVRSessionStore()
    let orchestrator = RLVRProcessOrchestrator(sessionStore: store)
    let script = """
    import json, signal, sys, time
    def on_int(signum, frame):
      print(json.dumps({"event":"stopped","step":0,"reason":"signal"}), flush=True)
      sys.exit(0)
    signal.signal(signal.SIGINT, on_int)
    print(json.dumps({"event":"started","run_id":"lifecycle","model_id":"test","algorithm":"dr_grpo","domain":"math","total_steps":5}), flush=True)
    while True:
      time.sleep(0.05)
    """

    try await orchestrator.start(
      executableURL: URL(filePath: "/usr/bin/python3"),
      arguments: ["-u", "-c", script]
    )
    let pid = try #require(await orchestrator.processIdentifier)
    try await Task.sleep(for: .milliseconds(150))

    await orchestrator.pause()
    #expect(store.runState == .paused)
    await orchestrator.resume()
    #expect(store.runState == .running)

    let stopStart = ContinuousClock.now
    await orchestrator.stop(gracePeriod: .seconds(2))
    let elapsed = ContinuousClock.now - stopStart

    #expect(elapsed < .seconds(2))
    #expect(await orchestrator.isRunning == false)
    #expect(kill(pid, 0) == -1)
    #expect(errno == ESRCH)
  }

  @Test @MainActor func `MachMemoryMonitor pressureLevel avoids redundant observation mutations`() {
    let monitor = MachMemoryMonitor()
    let base = MemorySnapshot(
      processFootprintBytes: 2 * 1_073_741_824,
      processResidentBytes: 2 * 1_073_741_824,
      systemWiredBytes: 4 * 1_073_741_824,
      systemActiveBytes: 3 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: 24 * 1_073_741_824,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 2 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: 16 * 1_073_741_824,
      hasUnifiedMemory: true
    )
    monitor.apply(snapshot: base)
    #expect(monitor.pressureLevel == .nominal)

    let didMutateSameLevel = OSAllocatedUnfairLock(initialState: false)
    withObservationTracking {
      _ = monitor.pressureLevel
    } onChange: {
      didMutateSameLevel.withLock { $0 = true }
    }

    let stillNominal = MemorySnapshot(
      processFootprintBytes: 3 * 1_073_741_824,
      processResidentBytes: 3 * 1_073_741_824,
      systemWiredBytes: 5 * 1_073_741_824,
      systemActiveBytes: 3 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: 24 * 1_073_741_824,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 3 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: 16 * 1_073_741_824,
      hasUnifiedMemory: true
    )
    monitor.apply(snapshot: stillNominal)
    #expect(!didMutateSameLevel.withLock { $0 })

    let didMutateNewLevel = OSAllocatedUnfairLock(initialState: false)
    withObservationTracking {
      _ = monitor.pressureLevel
    } onChange: {
      didMutateNewLevel.withLock { $0 = true }
    }

    let critical = MemorySnapshot(
      processFootprintBytes: 15 * 1_073_741_824,
      processResidentBytes: 15 * 1_073_741_824,
      systemWiredBytes: 6 * 1_073_741_824,
      systemActiveBytes: 3 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: 24 * 1_073_741_824,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 15 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: 16 * 1_073_741_824,
      hasUnifiedMemory: true
    )
    monitor.apply(snapshot: critical)
    #expect(didMutateNewLevel.withLock { $0 })
    #expect(monitor.pressureLevel == .critical)
  }

  @Test func `ProcessPipeDrainer handles over 128 KiB simultaneous stdout and stderr without deadlock`() throws {
    let proc = Process()
    proc.executableURL = URL(filePath: "/usr/bin/python3")
    proc.arguments = [
      "-c",
      "import sys; sys.stdout.write('O' * 262144); sys.stdout.flush(); sys.stderr.write('E' * 262144); sys.stderr.flush()",
    ]
    let result = try ProcessPipeDrainer.runAndDrain(proc)
    #expect(result.terminationStatus == 0)
    #expect(result.stdout.count == 262_144)
    #expect(result.stderr.count == 262_144)
  }

  @Test @MainActor func `RLVRFieldRenderer settles spring animation and wakes on new input`() throws {
    let device = try #require(MetalCapabilities.sharedDevice)
    let renderer = RLVRFieldRenderer(device: device)

    let sampleA = RolloutSnapshot(
      id: "r0",
      step: 0,
      promptID: "m0",
      domain: .math,
      completion: "\\boxed{1}",
      reward: 1.0,
      formatReward: 0.1,
      advantage: 0.8,
      tokenCount: 16,
      verifierPassed: true,
      verifierLatencyMs: 1.0
    )
    renderer.configure(rollouts: [sampleA], maxTokens: 64, selectedRolloutID: nil, onHoverIndex: { _ in }, onSelectRollout: { _ in })
    #expect(!renderer.isSettled)

    // Run until spring converges (well within 2s of 60Hz ticks).
    var settled = false
    for _ in 0..<180 {
      settled = renderer.stepSpring(dt: 1.0 / 60.0)
      if settled { break }
    }
    #expect(settled)
    #expect(renderer.isSettled)

    renderer.wakeRenderLoop()
    #expect(!renderer.isSettled)
  }
}
