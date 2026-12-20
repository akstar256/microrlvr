import Darwin
import Foundation
import MicroRLVRCore
import Testing

struct RLVRProcessOrchestratorTests {
  @Test @MainActor func `Streams 1000 synthetic NDJSON steps with zero drops or deadlocks`() async throws {
    let store = RLVRSessionStore()
    let document = MicroRLVRExperimentDocument()
    store.attach(document: document)

    let orchestrator = RLVRProcessOrchestrator(sessionStore: store)
    let script = """
    import json, sys
    print(json.dumps({"event":"started","run_id":"synth-1000","model_id":"test","algorithm":"dr_grpo","domain":"math","total_steps":1000}), flush=True)
    for i in range(1000):
      ev = {
        "event": "step",
        "step": i,
        "timestamp": "2026-12-20T12:00:00Z",
        "loss": 0.4 - i * 0.0001,
        "mean_reward": 0.5,
        "mean_format_reward": 0.1,
        "pass_rate": 0.5,
        "kl_divergence": 0.01,
        "mean_entropy": 1.1,
        "clip_fraction": 0.03,
        "mean_correct_length": 64.0,
        "mean_wrong_length": 70.0,
        "zero_advantage_skips": 0,
        "peak_memory_gib": 3.25,
        "tokens_per_sec": 92.0,
        "rollout_group": {
          "prompt_id": f"math-{i % 10}",
          "prompt": "test",
          "domain": "math",
          "samples": [
            {
              "id": f"s{i}-g0",
              "completion": "\\\\boxed{42}",
              "reward": 1.0,
              "format_reward": 0.1,
              "advantage": 0.5,
              "token_count": 4,
              "verifier_passed": True,
              "verifier_latency_ms": 1.2,
              "failure_reason": None,
              "stderr_snippet": "",
              "token_ids": [1, 2, 3, 4],
              "token_logprobs": [-0.1, -0.2, -0.3, -0.1],
              "token_entropies": [0.4, 0.5, 0.3, 0.2],
              "token_advantages": [0.5, 0.5, 0.5, 0.5]
            }
          ]
        }
      }
      print(json.dumps(ev), flush=True)
    print(json.dumps({"event":"completed","total_steps":1000,"checkpoint_path":"/tmp/ckpt"}), flush=True)
    """

    try await orchestrator.start(
      executableURL: URL(filePath: "/usr/bin/python3"),
      arguments: ["-u", "-c", script]
    )
    let exitCode = await orchestrator.waitForExit()

    #expect(exitCode == 0)
    #expect(store.droppedLineCount == 0)
    #expect(store.telemetry.count == 1000)
    #expect(store.rollouts.count == 1000)
    #expect(store.telemetry.first?.step == 0)
    #expect(store.telemetry.last?.step == 999)
    #expect(store.runState == .completed)
    #expect(document.telemetry.count == 1000)
    #expect(document.rollouts.count == 1000)
  }

  @Test @MainActor func `Stop mid-run terminates child process cleanly with no lingering process`() async throws {
    let store = RLVRSessionStore()
    let orchestrator = RLVRProcessOrchestrator(sessionStore: store)
    let marker = "microrlvr_stop_test_\(UUID().uuidString)"
    let script = """
    import json, signal, sys, time
    running = True
    def on_int(signum, frame):
      global running
      running = False
      print(json.dumps({"event":"stopped","step":0,"reason":"signal"}), flush=True)
      sys.exit(0)
    signal.signal(signal.SIGINT, on_int)
    print(json.dumps({"event":"started","run_id":"\(marker)","model_id":"test","algorithm":"grpo","domain":"math","total_steps":100}), flush=True)
    while running:
      time.sleep(0.05)
    """

    try await orchestrator.start(
      executableURL: URL(filePath: "/usr/bin/python3"),
      arguments: ["-u", "-c", script]
    )
    let pid = try #require(await orchestrator.processIdentifier)
    try await Task.sleep(for: .milliseconds(250))

    await orchestrator.stop(gracePeriod: .seconds(3))

    #expect(await orchestrator.isRunning == false)
    #expect(store.runState == .stopped)
    // Confirm OS reports no such process (ESRCH).
    let killCheck = kill(pid, 0)
    #expect(killCheck == -1)
    #expect(errno == ESRCH)
  }

  @Test @MainActor func `Stop falls back to SIGKILL when child ignores SIGINT`() async throws {
    let store = RLVRSessionStore()
    let orchestrator = RLVRProcessOrchestrator(sessionStore: store)
    let script = """
    import signal, time
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
      time.sleep(0.05)
    """

    try await orchestrator.start(
      executableURL: URL(filePath: "/usr/bin/python3"),
      arguments: ["-u", "-c", script]
    )
    let pid = try #require(await orchestrator.processIdentifier)
    try await Task.sleep(for: .milliseconds(200))

    await orchestrator.stop(gracePeriod: .milliseconds(400))

    #expect(await orchestrator.isRunning == false)
    let killCheck = kill(pid, 0)
    #expect(killCheck == -1)
    #expect(errno == ESRCH)
  }
}
