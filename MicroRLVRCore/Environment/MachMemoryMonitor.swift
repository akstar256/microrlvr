import Darwin
import Foundation
import Metal
import Observation

public struct MemorySnapshot: Equatable, Sendable {
  public enum PressureLevel: String, Equatable, Sendable {
    case nominal
    case elevated
    case critical

    public var label: String {
      switch self {
      case .nominal: "Nominal"
      case .elevated: "Elevated"
      case .critical: "Pressure"
      }
    }
  }

  public static let targetTrainingBudgetBytes: UInt64 = 12 * 1_073_741_824

  public let timestamp: Date
  public let processFootprintBytes: UInt64
  public let processResidentBytes: UInt64
  public let systemWiredBytes: UInt64
  public let systemActiveBytes: UInt64
  public let systemCompressedBytes: UInt64
  public let physicalMemoryBytes: UInt64
  public let metalDeviceName: String?
  public let metalAllocatedBytes: UInt64
  public let metalRecommendedWorkingSetBytes: UInt64
  public let hasUnifiedMemory: Bool
  public let kernelPressureLevel: Int32?

  public init(
    timestamp: Date = Date(),
    processFootprintBytes: UInt64,
    processResidentBytes: UInt64,
    systemWiredBytes: UInt64,
    systemActiveBytes: UInt64,
    systemCompressedBytes: UInt64,
    physicalMemoryBytes: UInt64,
    metalDeviceName: String?,
    metalAllocatedBytes: UInt64,
    metalRecommendedWorkingSetBytes: UInt64,
    hasUnifiedMemory: Bool,
    kernelPressureLevel: Int32? = nil
  ) {
    self.timestamp = timestamp
    self.processFootprintBytes = processFootprintBytes
    self.processResidentBytes = processResidentBytes
    self.systemWiredBytes = systemWiredBytes
    self.systemActiveBytes = systemActiveBytes
    self.systemCompressedBytes = systemCompressedBytes
    self.physicalMemoryBytes = physicalMemoryBytes
    self.metalDeviceName = metalDeviceName
    self.metalAllocatedBytes = metalAllocatedBytes
    self.metalRecommendedWorkingSetBytes = metalRecommendedWorkingSetBytes
    self.hasUnifiedMemory = hasUnifiedMemory
    self.kernelPressureLevel = kernelPressureLevel
  }

  public var processFootprintGiB: Double {
    Self.gib(processFootprintBytes)
  }

  public var systemWiredGiB: Double {
    Self.gib(systemWiredBytes)
  }

  public var systemInUseBytes: UInt64 {
    systemWiredBytes + systemActiveBytes + systemCompressedBytes
  }

  public var metalWorkingSetGiB: Double {
    Self.gib(metalRecommendedWorkingSetBytes)
  }

  public var physicalMemoryGiB: Double {
    Self.gib(physicalMemoryBytes)
  }

  public var metalWorkingSetUtilization: Double {
    guard metalRecommendedWorkingSetBytes > 0 else { return 0 }
    let numerator = max(metalAllocatedBytes, processFootprintBytes)
    return min(1.0, Double(numerator) / Double(metalRecommendedWorkingSetBytes))
  }

  public var systemMemoryUtilization: Double {
    guard physicalMemoryBytes > 0 else { return 0 }
    return min(1.0, Double(systemInUseBytes) / Double(physicalMemoryBytes))
  }

  public var pressureLevel: PressureLevel {
    if let kernelLevel = kernelPressureLevel {
      let metalRatio = metalRecommendedWorkingSetBytes > 0
        ? Double(max(metalAllocatedBytes, processFootprintBytes)) / Double(metalRecommendedWorkingSetBytes)
        : 0
      if kernelLevel >= 4 || metalRatio >= 0.90 {
        return .critical
      }
      if kernelLevel >= 2 || metalRatio >= 0.72 {
        return .elevated
      }
      return .nominal
    }
    if metalRecommendedWorkingSetBytes > 0 {
      let ratio = Double(max(metalAllocatedBytes, processFootprintBytes)) / Double(metalRecommendedWorkingSetBytes)
      if ratio >= 0.85 || systemMemoryUtilization >= 0.90 {
        return .critical
      }
      if ratio >= 0.65 || systemMemoryUtilization >= 0.78 {
        return .elevated
      }
      return .nominal
    }
    if systemMemoryUtilization >= 0.90 { return .critical }
    if systemMemoryUtilization >= 0.78 { return .elevated }
    return .nominal
  }

  public static func gib(_ bytes: UInt64) -> Double {
    Double(bytes) / 1_073_741_824.0
  }

  public static func formatGiB(_ bytes: UInt64, decimals: Int = 2) -> String {
    String(format: "%.\(decimals)f GiB", gib(bytes))
  }

  public static func formatMiB(_ bytes: UInt64, decimals: Int = 0) -> String {
    String(format: "%.\(decimals)f MiB", Double(bytes) / 1_048_576.0)
  }
}

public enum MachMemoryReader {
  private final class SharedDeviceBox: @unchecked Sendable {
    static let device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()
  }

  public static var sharedMetalDevice: (any MTLDevice)? {
    SharedDeviceBox.device
  }

  public static func capture(using device: (any MTLDevice)? = MachMemoryReader.sharedMetalDevice) -> MemorySnapshot {
    let (footprint, resident) = readTaskVMInfo()
    let (wired, active, compressed) = readHostVMStats()
    let kernelPressure = readKernelMemoryPressureLevel()
    let physical = ProcessInfo.processInfo.physicalMemory

    let metalName = device?.name
    let metalAllocated = device.map { UInt64($0.currentAllocatedSize) } ?? 0
    let metalWorkingSet = device.map { UInt64($0.recommendedMaxWorkingSetSize) } ?? 0
    let unified = device?.hasUnifiedMemory ?? false

    return MemorySnapshot(
      timestamp: Date(),
      processFootprintBytes: footprint,
      processResidentBytes: resident,
      systemWiredBytes: wired,
      systemActiveBytes: active,
      systemCompressedBytes: compressed,
      physicalMemoryBytes: physical,
      metalDeviceName: metalName,
      metalAllocatedBytes: metalAllocated,
      metalRecommendedWorkingSetBytes: metalWorkingSet,
      hasUnifiedMemory: unified,
      kernelPressureLevel: kernelPressure
    )
  }

  private static func readTaskVMInfo() -> (footprint: UInt64, resident: UInt64) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rebound, &count)
      }
    }
    guard result == KERN_SUCCESS else {
      return (0, 0)
    }
    return (UInt64(info.phys_footprint), UInt64(info.resident_size))
  }

  private static func readHostVMStats() -> (wired: UInt64, active: UInt64, compressed: UInt64) {
    var pageSize: vm_size_t = 0
    let hostPort = mach_host_self()
    defer { mach_port_deallocate(mach_task_self_, hostPort) }
    guard host_page_size(hostPort, &pageSize) == KERN_SUCCESS, pageSize > 0 else {
      return (0, 0, 0)
    }

    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &stats) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
        host_statistics64(hostPort, HOST_VM_INFO64, rebound, &count)
      }
    }
    guard result == KERN_SUCCESS else {
      return (0, 0, 0)
    }

    let size = UInt64(pageSize)
    let appPages = stats.internal_page_count > stats.purgeable_count
      ? (stats.internal_page_count - stats.purgeable_count)
      : stats.internal_page_count
    return (
      wired: UInt64(stats.wire_count) * size,
      active: UInt64(appPages) * size,
      compressed: UInt64(stats.compressor_page_count) * size
    )
  }

  private static func readKernelMemoryPressureLevel() -> Int32? {
    var level: Int32 = 0
    var size = MemoryLayout<Int32>.size
    guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else {
      return nil
    }
    return level
  }
}

@MainActor
@Observable
public final class MachMemoryMonitor {
  public private(set) var latest: MemorySnapshot
  public private(set) var pressureLevel: MemorySnapshot.PressureLevel = .nominal
  private var pollingTask: Task<Void, Never>?

  public init() {
    let initial = MachMemoryReader.capture()
    self.latest = initial
    self.pressureLevel = initial.pressureLevel
  }

  public func apply(snapshot: MemorySnapshot) {
    latest = snapshot
    if snapshot.pressureLevel != pressureLevel {
      pressureLevel = snapshot.pressureLevel
    }
  }

  public func refresh() {
    apply(snapshot: MachMemoryReader.capture())
  }

  public func startPolling(interval: Duration = .milliseconds(2500)) {
    guard pollingTask == nil else { return }
    pollingTask = Task { [weak self] in
      while !Task.isCancelled {
        let captureTask = Task.detached(priority: .utility) {
          MachMemoryReader.capture()
        }
        let snapshot = await captureTask.value
        if Task.isCancelled { break }
        self?.apply(snapshot: snapshot)
        try? await Task.sleep(for: interval)
      }
    }
  }

  public func stopPolling() {
    pollingTask?.cancel()
    pollingTask = nil
  }
}
