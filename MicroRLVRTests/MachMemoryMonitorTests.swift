import Foundation
import MicroRLVRCore
import Testing

struct MachMemoryMonitorTests {
  @Test func `Captures non-zero Mach footprint, resident, wired, and Metal working set bytes`() {
    let snapshot = MachMemoryReader.capture()

    #expect(snapshot.processFootprintBytes > 0)
    #expect(snapshot.processResidentBytes > 0)
    #expect(snapshot.systemWiredBytes > 0)
    #expect(snapshot.physicalMemoryBytes > 0)
    #expect(snapshot.metalDeviceName != nil)
    #expect(snapshot.metalRecommendedWorkingSetBytes > 0)
    #expect(snapshot.hasUnifiedMemory)
  }

  @Test func `Classifies memory pressure levels accurately`() {
    let ws: UInt64 = 16 * 1_073_741_824
    let physical: UInt64 = 24 * 1_073_741_824

    let nominal = MemorySnapshot(
      processFootprintBytes: 2 * 1_073_741_824,
      processResidentBytes: 2 * 1_073_741_824,
      systemWiredBytes: 4 * 1_073_741_824,
      systemActiveBytes: 4 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: physical,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 3 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: ws,
      hasUnifiedMemory: true
    )
    #expect(nominal.pressureLevel == .nominal)

    let elevated = MemorySnapshot(
      processFootprintBytes: 11 * 1_073_741_824,
      processResidentBytes: 11 * 1_073_741_824,
      systemWiredBytes: 4 * 1_073_741_824,
      systemActiveBytes: 4 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: physical,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 11 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: ws,
      hasUnifiedMemory: true
    )
    #expect(elevated.pressureLevel == .elevated)

    let critical = MemorySnapshot(
      processFootprintBytes: 15 * 1_073_741_824,
      processResidentBytes: 15 * 1_073_741_824,
      systemWiredBytes: 5 * 1_073_741_824,
      systemActiveBytes: 4 * 1_073_741_824,
      systemCompressedBytes: 0,
      physicalMemoryBytes: physical,
      metalDeviceName: "Apple M5",
      metalAllocatedBytes: 15 * 1_073_741_824,
      metalRecommendedWorkingSetBytes: ws,
      hasUnifiedMemory: true
    )
    #expect(critical.pressureLevel == .critical)
  }

  @Test @MainActor func `MainActor monitor refreshes snapshot state`() {
    let monitor = MachMemoryMonitor()
    let initialTimestamp = monitor.latest.timestamp
    monitor.refresh()
    #expect(monitor.latest.timestamp >= initialTimestamp)
    #expect(monitor.latest.processFootprintBytes > 0)
  }
}
