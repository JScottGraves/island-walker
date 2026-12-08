/// The sprint's key: Shift tapped, then pressed again within `window` and held. It sprints
/// for as long as that second press is held; a single hold is the run.
public struct SprintTrigger: Sendable {
    /// The longest first press that counts as a tap, and the most time from letting it go to
    /// the second press (s).
    public static let tap = 0.25
    public static let window = 0.3

    var down = false
    var pressedAt = -Double.infinity
    var tappedAt: Double?   // when a tap was let go
    public private(set) var sprinting = false

    public init() {}

    /// The shift key's state at `time` (s); whether it sprints now.
    public mutating func update(shift: Bool, time: Double) -> Bool {
        if shift && !down {
            // Pressed: the second press of a double tap sprints.
            sprinting = tappedAt.map { time - $0 <= Self.window } ?? false
            tappedAt = nil
            pressedAt = time
        } else if !shift && down {
            // Let go: a short press is a tap; any release ends the sprint.
            tappedAt = !sprinting && time - pressedAt <= Self.tap ? time : nil
            sprinting = false
        }
        down = shift
        return sprinting
    }
}
