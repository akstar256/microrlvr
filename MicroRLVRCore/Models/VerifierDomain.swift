import Foundation

public enum VerifierDomain: String, CaseIterable, Codable, Identifiable, Sendable {
  case python
  case sqlite
  case math

  public var id: String { rawValue }

  public var displayName: String {
    switch self {
    case .python: "Python Unit Tests"
    case .sqlite: "SQLite Equivalence"
    case .math: "Symbolic Math"
    }
  }

  public var systemImage: String {
    switch self {
    case .python: "chevron.left.forwardslash.chevron.right"
    case .sqlite: "tablecells"
    case .math: "function"
    }
  }

  public var description: String {
    switch self {
    case .python:
      "Resource-limited subprocess execution with CPU, RAM, and wall-clock caps."
    case .sqlite:
      "Ephemeral read-only in-memory SQLite result-set comparison against reference SQL."
    case .math:
      "Extracts final boxed expression and checks algebraic equivalence via SymPy."
    }
  }
}
