import Metal
import MicroRLVRCore

public struct MetalDeviceSummary: Equatable, Sendable {
  public let isAvailable: Bool
  public let deviceName: String
  public let hasUnifiedMemory: Bool
  public let recommendedMaxWorkingSetBytes: UInt64
  public let maxBufferLengthBytes: UInt64

  public init(
    isAvailable: Bool,
    deviceName: String,
    hasUnifiedMemory: Bool,
    recommendedMaxWorkingSetBytes: UInt64,
    maxBufferLengthBytes: UInt64
  ) {
    self.isAvailable = isAvailable
    self.deviceName = deviceName
    self.hasUnifiedMemory = hasUnifiedMemory
    self.recommendedMaxWorkingSetBytes = recommendedMaxWorkingSetBytes
    self.maxBufferLengthBytes = maxBufferLengthBytes
  }
}

public enum MetalCapabilities {
  private final class DeviceBox: @unchecked Sendable {
    static let device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()
  }

  public static var sharedDevice: (any MTLDevice)? {
    DeviceBox.device
  }

  public static func probe() -> MetalDeviceSummary {
    guard let device = sharedDevice else {
      return MetalDeviceSummary(
        isAvailable: false,
        deviceName: "Unavailable",
        hasUnifiedMemory: false,
        recommendedMaxWorkingSetBytes: 0,
        maxBufferLengthBytes: 0
      )
    }
    return MetalDeviceSummary(
      isAvailable: true,
      deviceName: device.name,
      hasUnifiedMemory: device.hasUnifiedMemory,
      recommendedMaxWorkingSetBytes: UInt64(device.recommendedMaxWorkingSetSize),
      maxBufferLengthBytes: UInt64(device.maxBufferLength)
    )
  }
}
