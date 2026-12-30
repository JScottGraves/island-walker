import Foundation

/// A place on the island worth jumping to, made from the structures the site planner placed
/// (structures.json): one per structure, except that the pieces of one kind (structures with a
/// `piece` property, such as the cargo yard's container, crates and pallets) make one together.
public struct Landmark: Sendable, Equatable {
    /// For a menu, such as "Control tower" ("Hangar 2" when there are several).
    public var name: String
    /// The structure type, such as "control-tower".
    public var kind: String
    /// The ids of the structures it is made of, in the planner's order.
    public var members: [String]
    /// The middle of its structures, metres (x east, y north).
    public var x: Double
    public var y: Double
    /// Radius of a circle around (x, y) holding all of it, metres.
    public var radius: Double
    /// The first structure's heading, degrees clockwise from north.
    public var heading: Double
    /// Something stands there (a Blender model: a building, a wreck, a prop), rather than
    /// open ground such as an apron or a runway.
    public var standing: Bool
}

public enum Landmarks {
    /// Every landmark of an island, in the order the site planner placed its structures, with
    /// the small props (a lone structure with no ground of its own: chocks, a cart, a pole)
    /// after the places, so the places get the selector's number keys.
    public static func list(_ structures: [Structure]) -> [Landmark] {
        let all = grouped(structures)
        let isProp = { (l: Landmark) in l.members.count == 1 && l.radius <= 1.5 }
        return all.filter { !isProp($0) } + all.filter(isProp)
    }

    static func grouped(_ structures: [Structure]) -> [Landmark] {
        // Group: each structure on its own, the pieces of a kind together.
        var groups: [[Structure]] = []
        var pieceGroup: [String: Int] = [:]
        for s in structures {
            if s.properties["piece"] != nil {
                if let g = pieceGroup[s.kind] { groups[g].append(s); continue }
                pieceGroup[s.kind] = groups.count
            }
            groups.append([s])
        }
        let counts = Dictionary(groups.map { ($0[0].kind, 1) }, uniquingKeysWith: +)
        var seen: [String: Int] = [:]
        return groups.map { members in
            let kind = members[0].kind
            var name = displayName(kind: kind)
            if counts[kind, default: 0] > 1 {
                seen[kind, default: 0] += 1
                name += " \(seen[kind]!)"
            }
            let n = Double(members.count)
            let x = members.map(\.x).reduce(0, +) / n, y = members.map(\.y).reduce(0, +) / n
            var radius = 0.0
            for s in members {
                let dx = s.x - x, dy = s.y - y
                radius = Swift.max(radius, (dx * dx + dy * dy).squareRoot() + Swift.max(s.radius, 1.5))
            }
            return Landmark(name: name, kind: kind, members: members.map(\.id), x: x, y: y, radius: radius,
                            heading: members[0].heading,
                            standing: members.contains { $0.properties["model"] != nil })
        }
    }

    /// "control-tower" → "Control tower"; a few kinds have a better name of their own.
    public static func displayName(kind: String) -> String {
        if let special = names[kind] { return special }
        let words = kind.replacingOccurrences(of: "-", with: " ").replacingOccurrences(of: "_", with: " ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    static let names = ["cargo": "Cargo yard"]

    /// Where to stand to see a landmark, and the heading (radians clockwise from north).
    public struct Spot: Sendable, Equatable {
        public var x: Double
        public var y: Double
        public var yaw: Double
    }

    /// Where the walker arrives at a landmark: open ground (an apron, a taxiway) in its
    /// middle, looking along it; anything standing (a building, a wreck) from a few metres
    /// outside it on dry land, out of every other building, at the height of its middle as
    /// near as can be (not up a bank or down in a ditch), facing it.
    public static func approach(to landmark: Landmark, among structures: [Structure],
                                ground: (Double, Double) -> Double, seaLevel: Double = 0,
                                clearance: Double = 8) -> Spot {
        let radians = Double.pi / 180
        guard landmark.standing else {
            return Spot(x: landmark.x, y: landmark.y, yaw: landmark.heading * radians)
        }
        let obstacles = structures.filter { $0.properties["model"] != nil && !landmark.members.contains($0.id) }
        let middle = ground(landmark.x, landmark.y)
        let reach = landmark.radius + clearance
        var best: (spot: Spot, cost: Double)?
        for k in 0..<24 {
            // Starting from the front (+u), round both ways.
            let step = Double((k + 1) / 2) * (k % 2 == 0 ? 1 : -1)
            let a = (landmark.heading + step * 15) * radians
            let x = landmark.x + sin(a) * reach, y = landmark.y + cos(a) * reach
            let h = ground(x, y)
            guard h > seaLevel + 0.5 else { continue }
            let blocked = obstacles.contains { s in
                ((x - s.x) * (x - s.x) + (y - s.y) * (y - s.y)).squareRoot() < Swift.max(s.radius, 2) + 1.5
            }
            guard !blocked else { continue }
            let cost = abs(h - middle)
            if best == nil || cost < best!.cost - 0.25 {
                best = (Spot(x: x, y: y, yaw: atan2(landmark.x - x, landmark.y - y)), cost)
            }
        }
        return best?.spot ?? Spot(x: landmark.x, y: landmark.y, yaw: landmark.heading * radians)
    }
}
