/// The buildings put together from the building kit (models/kit_building.py), by model name.
/// Each one gets the shared checks (KitBuildingTests, ZFightTests, RoomPlanTests) and, where
/// it stands on the island, `NAME-front` and `NAME-in` snapshot views. tools/new_building.py
/// adds a new building here.
public enum KitBuildings {
    public static let names = ["barracks", "pilot-shack", "research-hut"]

    /// Generic views of a kit building, in its model's coordinates (Blender's x and y): `front`
    /// out in front of it, looking at its middle; `in` at eye height on its floor in the
    /// middle of the front half, looking along it to the west end.
    public static let views: [(suffix: String, from: (x: Double, y: Double), at: (x: Double, y: Double),
                               pitch: Double, eye: Double?)] = [
        ("front", (2, -14), (0, 0), 6, nil),
        ("in", (1, -0.8), (-4, -0.3), -6, 1.9),
    ]
}
