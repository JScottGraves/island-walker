#if os(macOS)
import SwiftUI

/// The landmark selector (L): a list of the island's landmarks, made from the structures the
/// site planner placed, that teleports the walker to the one picked. The coordinator fills
/// `names` and handles `onPick`; the menu is drawn over the island by `LandmarkMenu`.
final class LandmarkPicker: ObservableObject {
    @Published var open = false
    @Published var names: [String] = []
    /// The highlighted row (arrows move it, Return picks it).
    @Published var selected = 0
    /// Called with the row picked; the menu has already closed.
    var onPick: ((Int) -> Void)?
    /// Called when the menu closes, picked or not.
    var onClose: (() -> Void)?

    func show(_ names: [String]) {
        self.names = names
        selected = Swift.min(selected, Swift.max(names.count - 1, 0))
        open = true
    }

    func close() {
        guard open else { return }
        open = false
        onClose?()
    }

    func move(_ by: Int) {
        guard !names.isEmpty else { return }
        selected = (selected + by + names.count) % names.count
    }

    func pick(_ i: Int) {
        guard names.indices.contains(i) else { return }
        selected = i
        close()
        onPick?(i)
    }

    /// A key while the menu is open: arrows move, Return picks, 1–9 pick that row, Esc or L
    /// closes. Every key is taken while it is open (none reach the walker).
    func handle(keyCode: UInt16, characters: String?) {
        switch keyCode {
        case 126: move(-1)                  // up
        case 125: move(1)                   // down
        case 36, 76: pick(selected)         // Return, keypad Enter
        case 53, 37: close()                // Esc, L
        default:
            if let c = characters, let n = Int(c), (1...9).contains(n) { pick(n - 1) }
        }
    }
}

/// The selector drawn over the island while it is open.
struct LandmarkMenu: View {
    @ObservedObject var picker: LandmarkPicker

    var body: some View {
        if picker.open {
            VStack(alignment: .leading, spacing: 2) {
                Text("Landmarks")
                    .font(.headline)
                    .padding(.bottom, 6)
                if picker.names.isEmpty {
                    Text("This island has no landmarks.")
                        .foregroundStyle(.secondary)
                }
                ForEach(Array(picker.names.enumerated()), id: \.offset) { i, name in
                    Button { picker.pick(i) } label: {
                        HStack(spacing: 10) {
                            Text(i < 9 ? "\(i + 1)" : " ")
                                .font(.body.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 14, alignment: .trailing)
                            Text(name)
                            Spacer(minLength: 0)
                        }
                        .padding(.vertical, 4)
                        .padding(.horizontal, 8)
                        .contentShape(Rectangle())
                        .background(RoundedRectangle(cornerRadius: 5)
                            .fill(i == picker.selected ? Color.accentColor.opacity(0.35) : Color.clear))
                    }
                    .buttonStyle(.plain)
                    .onHover { inside in if inside { picker.selected = i } }
                }
                Text("↑↓ and Return, or 1–9 · Esc closes")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.top, 8)
            }
            .padding(16)
            .frame(width: 260)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
            .padding(24)
        }
    }
}
#endif
