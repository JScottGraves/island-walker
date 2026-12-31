import XCTest
import simd
@testable import IslandCore

/// Models made in Blender (docs/models.md): .glb files read into a building mesh in a
/// structure's frame, their materials from their names, their colliders as walker walls.
final class StructureModelTests: XCTestCase {
    /// A .glb holding one triangle under a translated node, in material `material` (colour
    /// `colour`), and a unit-box collider node named COL_box at (`collider`) in glTF's frame.
    func glb(material: String, colour: [Double], translation: [Double], collider: [Double]) -> Data {
        // Triangle (glTF frame: y up): three positions, normals all +y, indices 0 1 2.
        var bin = Data()
        func floats(_ v: [Float]) { v.forEach { var f = $0; bin.append(Data(bytes: &f, count: 4)) } }
        floats([0, 0, 0, 1, 0, 0, 0, 0, -1])                    // positions (36 B)
        floats([0, 1, 0, 0, 1, 0, 0, 1, 0])                     // normals (36 B)
        for i: UInt16 in [0, 1, 2] { var x = i; bin.append(Data(bytes: &x, count: 2)) }   // indices (6 B)
        bin.append(contentsOf: [0, 0])                          // pad to 80
        // Collider: a box from (-1,0,-1) to (1,1,1) (positions only, 8 corners, 12 triangles).
        let boxStart = bin.count
        var corners: [Float] = []
        for x: Float in [-1, 1] { for y: Float in [0, 1] { for z: Float in [-1, 1] { corners += [x, y, z] } } }
        floats(corners)                                         // 96 B
        let boxIndices: [UInt16] = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1,
                                    2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
        let boxIndexStart = bin.count
        for i in boxIndices { var x = i; bin.append(Data(bytes: &x, count: 2)) }
        while bin.count % 4 != 0 { bin.append(0) }
        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0, 1]]],
            "nodes": [["name": "plate", "mesh": 0, "translation": translation],
                      ["name": "COL_box", "mesh": 1, "translation": collider]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0, "NORMAL": 1], "indices": 2, "material": 0]]],
                       ["primitives": [["attributes": ["POSITION": 3], "indices": 4, "material": 0]]]],
            "materials": [["name": material, "pbrMetallicRoughness": ["baseColorFactor": colour]]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": 36],
                            ["buffer": 0, "byteOffset": 36, "byteLength": 36],
                            ["buffer": 0, "byteOffset": 72, "byteLength": 6],
                            ["buffer": 0, "byteOffset": boxStart, "byteLength": 96],
                            ["buffer": 0, "byteOffset": boxIndexStart, "byteLength": boxIndices.count * 2]],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"],
                          ["bufferView": 3, "componentType": 5126, "count": 8, "type": "VEC3"],
                          ["bufferView": 4, "componentType": 5123, "count": boxIndices.count, "type": "SCALAR"]],
        ]
        var text = try! JSONSerialization.data(withJSONObject: json)
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func word(_ w: UInt32) { var x = w; out.append(Data(bytes: &x, count: 4)) }
        word(0x4654_6C67); word(2); word(UInt32(12 + 8 + text.count + 8 + bin.count))
        word(UInt32(text.count)); word(0x4E4F_534A); out.append(text)
        word(UInt32(bin.count)); word(0x004E_4942); out.append(bin)
        return out
    }

    /// glTF's frame (x, y up, z) is Blender's (x, z, −y): +X along the structure's axis, Blender's
    /// −Y (the model's front) towards +v, up up.
    func testReadsATriangleIntoTheStructuresFrame() throws {
        let model = try StructureModel(glb: glb(material: "paint_red.001", colour: [0.6, 0.05, 0.04, 1],
                                                translation: [2, 0.5, 3], collider: [10, 0, 0]))
        XCTAssertEqual(model.mesh.triangleCount, 1)
        let p = model.mesh.vertices.map(\.position)
        XCTAssertEqual(Set(p.map { [$0.x, $0.y, $0.z] }), [[2, 3, 0.5], [3, 3, 0.5], [2, 2, 0.5]])
        for v in model.mesh.vertices {
            XCTAssertEqual(v.normal, SIMD3(0, 0, 1))
            XCTAssertEqual(v.material, .paint)
            XCTAssertEqual(v.colour.x, 0.6, accuracy: 1e-6)
            XCTAssertEqual(v.colour.y, 0.05, accuracy: 1e-6)
            // A flat floor: the pattern lies along u and v, in metres.
            XCTAssertEqual(v.uv, SIMD2(v.position.x, v.position.y))
        }
        // Still wound counter-clockwise seen from where its normal points, in a right-handed
        // frame (u, −v, z) like the world's (east, north, up) after the structure's turn.
        let flip = SIMD3<Float>(1, -1, 1)
        let a = p[Int(model.mesh.indices[0])] * flip, b = p[Int(model.mesh.indices[1])] * flip,
            c = p[Int(model.mesh.indices[2])] * flip
        XCTAssertGreaterThan(simd_dot(simd_cross(b - a, c - a), SIMD3(0, 0, 1)), 0)
    }

    /// A material whose name ends in `_untraced` is drawn but left out of the rays' triangles
    /// (the hangar's inside skin: the outside already stops the light); others are traced.
    func testUntracedMaterials() throws {
        let inside = try StructureModel(glb: glb(material: "concrete_untraced", colour: [1, 1, 1, 1],
                                                 translation: [0, 0, 0], collider: [10, 0, 0]))
        XCTAssertEqual(inside.mesh.triangleCount, 1)
        XCTAssertTrue(inside.mesh.vertices.allSatisfy { !$0.traced })
        XCTAssertEqual(inside.mesh.vertices.first?.material, .concrete)
        let outside = try StructureModel(glb: glb(material: "concrete.untraced_not", colour: [1, 1, 1, 1],
                                                  translation: [0, 0, 0], collider: [10, 0, 0]))
        XCTAssertTrue(outside.mesh.vertices.allSatisfy(\.traced))
    }

    func testCollidersAreWallsNotTriangles() throws {
        let model = try StructureModel(glb: glb(material: "concrete", colour: [1, 1, 1, 1], translation: [0, 0, 0],
                                                collider: [10, 0, -4]))
        XCTAssertEqual(model.mesh.triangleCount, 1)
        XCTAssertEqual(model.colliders.count, 1)
        let box = model.colliders[0]
        // x 9…11 → u; z −5…−3 → v.
        XCTAssertEqual(box.lo, SIMD2(9, -5))
        XCTAssertEqual(box.hi, SIMD2(11, -3))
        let walls = model.walls()
        XCTAssertEqual(walls.count, 4)
        XCTAssertLessThan(walls.map { $0.distance(u: 9, v: -4) }.min()!, 1e-9)
        XCTAssertGreaterThan(walls.map { $0.distance(u: 10, v: -4) }.min()!, 0.9)
    }

    /// Colliders keep their height: the walker stands on a low one and is walled off by a
    /// tall one. A collider round drawn parts taller than itself (a tank inside its dike's
    /// box) is as tall as they are.
    func testCollidersKeepTheirHeights() throws {
        // The unit box (glTF y 0…1) lifted 0.5: up 0.5…1.5; the plate's triangle at y 0.2 is
        // outside its footprint.
        let model = try StructureModel(glb: glb(material: "concrete", colour: [1, 1, 1, 1], translation: [0, 0.2, 0],
                                                collider: [10, 0.5, -4]))
        XCTAssertEqual(model.boxes.count, 1)
        XCTAssertEqual(model.boxes[0].bottom, 0.5, accuracy: 1e-9)
        XCTAssertEqual(model.boxes[0].top, 1.5, accuracy: 1e-9)
        // The plate moved into the box's footprint and up to 3 m: the box stands as tall.
        let covered = try StructureModel(glb: glb(material: "concrete", colour: [1, 1, 1, 1], translation: [10, 3, -4],
                                                  collider: [10, 0.5, -4]))
        XCTAssertEqual(covered.boxes[0].top, 3, accuracy: 1e-6)
    }

    /// The real models' colliders stand as tall as what they fend the walker off.
    func testModelCollidersAreTallerThanAHop() throws {
        for name in ["avgas-tank", "floodlight-pole", "pilot-shack"] {
            let model = try StructureModel.named(name)
            XCTAssertFalse(model.boxes.isEmpty, name)
            // (The shack's floor and furniture inside are low: its walls and roof fend it off.)
            for b in model.boxes where b.kind == .solid && (name != "pilot-shack" || b.bottom < 0.1 || b.bottom > 2) {
                XCTAssertGreaterThan(b.top, 1.2, name)
            }
        }
    }

    func testMaterialsFromTheirNames() {
        XCTAssertEqual(StructureModel.material(named: "concrete"), .concrete)
        XCTAssertEqual(StructureModel.material(named: "steel.002"), .steel)
        XCTAssertEqual(StructureModel.material(named: "galvanised"), .galvanised)
        XCTAssertEqual(StructureModel.material(named: "rubber_hose"), .rubber)
        XCTAssertEqual(StructureModel.material(named: "block"), .block)
        XCTAssertEqual(StructureModel.material(named: "Paint_Blue"), .paint)
        // Anything else is paint in its own colour.
        XCTAssertEqual(StructureModel.material(named: "Material"), .paint)
    }

    func testRejectsWhatIsNotAGLB() {
        XCTAssertThrowsError(try StructureModel(glb: Data("not a model".utf8)))
    }

    /// The airfield's fuel tank, as built by models/avgas_station.py from two Meshy models:
    /// the tank in its dike and the dispenser, each baked to its own texture set, joined by
    /// a galvanised outlet pipe with a red valve.
    func testAvgasTankModel() throws {
        let model = try StructureModel.named("avgas-tank")
        XCTAssertGreaterThan(model.mesh.triangleCount, 9000)
        XCTAssertLessThan(model.mesh.triangleCount, 14000)
        let materials = Set(model.mesh.vertices.map(\.material))
        XCTAssertEqual(materials, [.textured, .galvanised, .paint])
        XCTAssertEqual(model.textureSets.count, 2)
        XCTAssertTrue(model.lamps.isEmpty)
        let p = model.mesh.vertices.map(\.position)
        let lo = p.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1) }
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        // A 9.2 × 5.2 m dike, the dispenser in front of it (+v), the platform's rail about
        // 4.4 m up, footings 0.4 m down.
        XCTAssertEqual(lo.x, -4.6, accuracy: 0.05)
        XCTAssertEqual(hi.x, 4.6, accuracy: 0.05)
        XCTAssertEqual(lo.y, -2.6, accuracy: 0.05)
        XCTAssertGreaterThan(hi.y, 4.0)
        XCTAssertLessThan(hi.y, 5.0)
        XCTAssertGreaterThan(hi.z, 4.0)
        XCTAssertLessThan(hi.z, 4.7)
        XCTAssertEqual(lo.z, -0.4, accuracy: 0.01)
        for v in model.mesh.vertices { XCTAssertEqual(simd_length(v.normal), 1, accuracy: 1e-3) }
        // The dike and the dispenser fend the walker off.
        XCTAssertEqual(model.colliders.count, 2)
        XCTAssertEqual(model.walls().count, 8)
        // Loaded once.
        XCTAssertEqual(try StructureModel.named("avgas-tank").mesh.triangleCount, model.mesh.triangleCount)
        XCTAssertThrowsError(try StructureModel.named("no-such-model"))
    }

    /// A .glb with a spot light (KHR_lights_punctual, pointing along its node's −z) tilted
    /// 60° down towards glTF's −z, and a SUN_panel node 10 m up holding one triangle 1 m in
    /// front of it (glTF +z, the model's front).
    func lampGLB(pointLight: String = "fill") -> Data {
        var bin = Data()
        func floats(_ v: [Float]) { v.forEach { var f = $0; bin.append(Data(bytes: &f, count: 4)) } }
        floats([-0.1, 0, 1, 0.1, 0, 1, 0, 0.1, 1])              // positions (36 B), 1 m in front (+z)
        floats([0, 0, 1, 0, 0, 1, 0, 0, 1])                     // normals (36 B), facing front
        let s = Float(sin(-Double.pi / 6)), c = Float(cos(-Double.pi / 6))
        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": ["KHR_lights_punctual": ["lights": [
                ["type": "spot", "name": "LAMP_left", "color": [1, 0.5, 0.1], "intensity": 100,
                 "spot": ["innerConeAngle": 0.4, "outerConeAngle": 0.8]],
                ["type": "point", "name": pointLight]]]],
            "scene": 0,
            "scenes": [["nodes": [0, 1, 3]]],
            "nodes": [["name": "LAMP_left", "translation": [1, 9, 2], "rotation": [Double(s), 0, 0, Double(c)],
                       "extensions": ["KHR_lights_punctual": ["light": 0]]],
                      ["name": "SUN_panel", "translation": [0, 10, 0], "children": [2]],
                      ["name": "cells", "mesh": 0],
                      ["name": pointLight, "extensions": ["KHR_lights_punctual": ["light": 1]]]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0, "NORMAL": 1], "material": 0]]]],
            "materials": [["name": "solar", "pbrMetallicRoughness": ["baseColorFactor": [0.1, 0.1, 0.3, 1]]]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": 36],
                            ["buffer": 0, "byteOffset": 36, "byteLength": 36]],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"]],
        ]
        var text = try! JSONSerialization.data(withJSONObject: json)
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func word(_ w: UInt32) { var x = w; out.append(Data(bytes: &x, count: 4)) }
        word(0x4654_6C67); word(2); word(UInt32(12 + 8 + text.count + 8 + bin.count))
        word(UInt32(text.count)); word(0x4E4F_534A); out.append(text)
        word(UInt32(bin.count)); word(0x004E_4942); out.append(bin)
        return out
    }

    /// Spot lights in the model are its lamps, in the structure's frame; other lights aren't.
    func testSpotLightsAreLamps() throws {
        let model = try StructureModel(glb: lampGLB())
        XCTAssertEqual(model.lamps.count, 1)
        let lamp = model.lamps[0]
        XCTAssertEqual(lamp.name, "LAMP_left")
        // glTF (1, 9, 2) → (u 1, v 2, up 9).
        XCTAssertEqual(lamp.position.x, 1, accuracy: 1e-9)
        XCTAssertEqual(lamp.position.y, 2, accuracy: 1e-9)
        XCTAssertEqual(lamp.position.z, 9, accuracy: 1e-9)
        // −z turned 60° down: glTF (0, −0.866, −0.5) → (u 0, v −0.5, up −0.866).
        XCTAssertEqual(lamp.direction.x, 0, accuracy: 1e-6)
        XCTAssertEqual(lamp.direction.y, -0.5, accuracy: 1e-6)
        XCTAssertEqual(lamp.direction.z, -0.866025, accuracy: 1e-6)
        XCTAssertEqual(lamp.innerCone, 0.4, accuracy: 1e-9)
        XCTAssertEqual(lamp.outerCone, 0.8, accuracy: 1e-9)
        XCTAssertEqual(StructureModel.material(named: "solar"), .solar)
        XCTAssertEqual(StructureModel.material(named: "lamp_glass"), .lamp)
    }

    /// A point light named LAMP_... is a bare bulb: a lamp lighting every way (pointing down,
    /// its cone open all round). Point lights with other names (a modeller's fill) aren't.
    func testNamedPointLightsAreBulbs() throws {
        let model = try StructureModel(glb: lampGLB(pointLight: "LAMP_bulb"))
        XCTAssertEqual(Set(model.lamps.map(\.name)), ["LAMP_left", "LAMP_bulb"])
        let bulb = try XCTUnwrap(model.lamps.first { $0.name == "LAMP_bulb" })
        XCTAssertEqual(bulb.direction.z, -1, accuracy: 1e-9)
        XCTAssertEqual(bulb.outerCone, Double.pi, accuracy: 1e-9)
        XCTAssertGreaterThan(bulb.innerCone, 0.9 * Double.pi)
    }

    /// A camera put by its model's own coordinates (Blender's x, y): standing at one point and
    /// looking at another, wherever the structure stands and whichever way it's turned.
    func testLookFromModelPoints() {
        for heading in [0.0, 90, 137, 270] {
            let s = Structure(id: "hut", kind: "pilot-shack", x: 500, y: 700, heading: heading, elevation: 0, slope: 0,
                              zones: [], properties: [:])
            let cam = s.look(from: (x: 0, y: -4), at: (x: 0, y: 0))
            // 4 m out of its front (Blender -Y, the model's +v), facing back at its middle.
            let back = s.world(u: 0, v: 4)
            XCTAssertEqual(cam.x, back.x, accuracy: 1e-9, "heading \(heading)")
            XCTAssertEqual(cam.y, back.y, accuracy: 1e-9, "heading \(heading)")
            XCTAssertEqual(cam.x + 4 * sin(cam.yaw), 500, accuracy: 1e-9, "heading \(heading)")
            XCTAssertEqual(cam.y + 4 * cos(cam.yaw), 700, accuracy: 1e-9, "heading \(heading)")
        }
    }

    /// Nodes named SUN_… turn about their own origin so their front faces the equator (south,
    /// on a northern island) whichever way their structure is turned.
    func testSunNodesFaceSouth() throws {
        for heading in [0.0, 37, 90, 200, 300] {
            let s = Structure(id: "pole", kind: "floodlight", x: 500, y: 700, heading: heading, elevation: 0, slope: 0,
                              zones: [], properties: [:])
            let model = try StructureModel(glb: lampGLB()).turned(for: s)
            let p = model.mesh.vertices.map(\.position)
            let centre = p.reduce(SIMD3<Float>.zero, +) / Float(p.count)
            let w = s.world(u: Double(centre.x), v: Double(centre.y))
            // 1 m south of the pivot (straight above the origin), still 10 m up.
            XCTAssertEqual(w.x - 500, 0, accuracy: 1e-4, "heading \(heading)")
            XCTAssertEqual(w.y - 700, -1, accuracy: 1e-4, "heading \(heading)")
            XCTAssertEqual(Double(centre.z), 10 + 0.1 / 3, accuracy: 1e-5)
            // Its normal turned with it: facing south.
            for v in model.mesh.vertices {
                let n = v.normal
                let east = Double(n.x) * s.axis.x + Double(n.y) * s.axis.y
                let north = Double(n.x) * s.axis.y - Double(n.y) * s.axis.x
                XCTAssertEqual(east, 0, accuracy: 1e-5)
                XCTAssertEqual(north, -1, accuracy: 1e-5)
            }
            // The lamp isn't under a SUN_ node: it stays.
            XCTAssertEqual(model.lamps[0].position.y, 2, accuracy: 1e-9)
        }
    }

    /// The apron floodlight, as built by models/floodlight_pole.py: two floodlights splayed
    /// apart and tipped down at the front, a solar panel on top.
    func testFloodlightPoleModel() throws {
        let model = try StructureModel.named("floodlight-pole")
        XCTAssertGreaterThan(model.mesh.triangleCount, 500)
        XCTAssertLessThan(model.mesh.triangleCount, 5000)
        XCTAssertEqual(Set(model.mesh.vertices.map(\.material)), [.concrete, .galvanised, .paint, .lamp, .solar, .rubber])
        XCTAssertEqual(model.lamps.map(\.name).sorted(), ["LAMP_left", "LAMP_right"])
        for lamp in model.lamps {
            let side: Double = lamp.name == "LAMP_left" ? -1 : 1
            XCTAssertEqual(lamp.position.x, side * 0.6, accuracy: 0.15)
            XCTAssertEqual(lamp.position.z, 8.4, accuracy: 0.2)
            // Forward (+v), tipped 20° down, splayed 32° out.
            XCTAssertEqual(lamp.direction.z, -sin(20 * Double.pi / 180), accuracy: 1e-3)
            XCTAssertEqual(atan2(lamp.direction.x, lamp.direction.y) * 180 / Double.pi, side * 32, accuracy: 0.1)
            XCTAssertEqual(lamp.outerCone, 55 * Double.pi / 180, accuracy: 1e-3)
            XCTAssertLessThan(lamp.innerCone, lamp.outerCone)
        }
        let p = model.mesh.vertices.map(\.position)
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(hi.z, 10.1, accuracy: 0.15)
        XCTAssertEqual(model.colliders.count, 1)
        // The panel's cells face up and to the front before turning (22° tilt).
        let cells = model.mesh.vertices.filter { $0.material == .solar && $0.normal.z > 0.5 }
        XCTAssertFalse(cells.isEmpty)
        for c in cells {
            XCTAssertEqual(Double(c.normal.z), cos(22 * Double.pi / 180), accuracy: 1e-3)
            XCTAssertEqual(Double(c.normal.y), sin(22 * Double.pi / 180), accuracy: 1e-3)
        }
    }

    /// The barracks, put together by models/barracks.py from the building kit's parts
    /// (models/barracks_kit.py): a 12 by 6 m block hut on a raised slab under a pitched
    /// corrugated roof, a dormitory and an NCO's room, one bulb hanging in the dormitory.
    /// The barracks' furniture stands inside its rooms: no prop's box reaches into the outer
    /// walls (inner faces at u ±5.9, v ±2.9) or across the partition (u 2.9 to 3.1).
    func testBarracksFurnitureStaysInsideTheWalls() throws {
        let model = try StructureModel.named("barracks")
        let props = model.boxes.filter { $0.kind == .solid }
        XCTAssertFalse(props.isEmpty)
        for b in props {
            XCTAssertGreaterThanOrEqual(b.lo.x, -5.9, "\(b)")
            XCTAssertLessThanOrEqual(b.hi.x, 5.9, "\(b)")
            XCTAssertGreaterThanOrEqual(b.lo.y, -2.9, "\(b)")
            XCTAssertLessThanOrEqual(b.hi.y, 2.9, "\(b)")
            XCTAssertTrue(b.hi.x <= 2.9 || b.lo.x >= 3.1, "across the partition: \(b)")
        }
    }

    func testBarracksModel() throws {
        let model = try StructureModel.named("barracks")
        XCTAssertGreaterThan(model.mesh.triangleCount, 20_000)
        XCTAssertLessThan(model.mesh.triangleCount, 150_000)
        // The kit's parts textured from its two shared sheets (the shell's and the door's).
        XCTAssertGreaterThanOrEqual(model.textureSets.count, 2)
        XCTAssertTrue(model.mesh.vertices.contains { $0.material == .textured })
        XCTAssertEqual(model.lamps.map(\.name), ["LAMP_dorm"])
        XCTAssertEqual(model.lamps[0].position.z, 2.85, accuracy: 0.2)
        // About 12.6 by 6.6 m over its piers, the ridge up at about 4.8 m.
        let p = model.mesh.vertices.map(\.position)
        let lo = p.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1) }
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(Double(hi.x - lo.x), 13.4, accuracy: 0.8)
        XCTAssertEqual(Double(hi.y - lo.y), 7.4, accuracy: 0.8)
        XCTAssertEqual(Double(hi.z), 4.6, accuracy: 0.4)
        // Floors: the slab (its top 0.3 m up) and the two steps.
        let floors = model.boxes.filter { $0.kind == .floor }
        XCTAssertTrue(floors.contains { abs($0.top - 0.3) < 0.02 && $0.hi.x - $0.lo.x > 12 })
        // The walls' colliders (one a wall line, gaps at its doorways) reach the eaves.
        let walls = model.boxes.filter { $0.kind == .wall }
        XCTAssertEqual(walls.count, 8)
        for w in walls { XCTAssertEqual(w.top, 3.05, accuracy: 0.05) }
    }

    /// The pilot shack, as built by models/pilot_shack.py: a block hut with a lean-to roof, its
    /// door at the front (+v) under one caged bulkhead lamp, a radio mast on the roof.
    func testPilotShackModel() throws {
        // Built from the building kit (models/pilot_shack.py, models/kit_building.py): one bay
        // by two under a gable, its gable end with the door and a window to the front (+v).
        let model = try StructureModel.named("pilot-shack")
        XCTAssertGreaterThan(model.mesh.triangleCount, 10000)
        XCTAssertLessThan(model.mesh.triangleCount, 60000)
        XCTAssertGreaterThanOrEqual(model.textureSets.count, 2)
        XCTAssertTrue(model.mesh.vertices.contains { $0.material == .textured })
        XCTAssertTrue(Set(model.mesh.vertices.map(\.material)).isSuperset(of: [.galvanised, .lamp, .rubber]))
        // One lamp over the door: under the ring beam, just out from the front wall, looking
        // down and out at the step.
        XCTAssertEqual(model.lamps.map(\.name), ["LAMP_door"])
        let lamp = model.lamps[0]
        XCTAssertEqual(lamp.position.z, 2.45, accuracy: 0.15)
        XCTAssertGreaterThan(lamp.position.y, 1.8)
        XCTAssertLessThan(lamp.position.y, 2.0)
        XCTAssertLessThan(lamp.direction.z, -0.6)
        XCTAssertGreaterThan(lamp.direction.y, 0.2)
        XCTAssertGreaterThan(lamp.outerCone, 60 * Double.pi / 180)
        // The mast stands well over the ridge.
        let p = model.mesh.vertices.map(\.position)
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        XCTAssertGreaterThan(hi.z, 6)
        XCTAssertLessThan(hi.z, 8.5)
        // Colliders: the walls 6.3 by 3.3 m over the piers, up to the ring beam's top, the
        // front one in two either side of the doorway (under the lamp).
        let walls = model.boxes.filter { $0.kind == .wall }
        let wlo = walls.map(\.lo).reduce(SIMD3(repeating: Double.infinity)) { pointwiseMin($0, $1) }
        let whi = walls.map(\.hi).reduce(SIMD3(repeating: -Double.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(whi.x - wlo.x, 6.3, accuracy: 0.05)
        XCTAssertEqual(whi.y - wlo.y, 3.3, accuracy: 0.05)
        for w in walls { XCTAssertEqual(w.top, 3.05, accuracy: 0.05) }
        let front = walls.filter { $0.lo.y > 1.3 }.sorted { $0.lo.x < $1.lo.x }
        XCTAssertEqual(front.count, 2)
        if front.count == 2 {
            XCTAssertGreaterThan(front[1].lo.x - front[0].hi.x, 1.15)
            XCTAssertEqual((front[0].hi.x + front[1].lo.x) / 2, lamp.position.x, accuracy: 0.05)
        }
        // The slab to stand on, 0.3 m up (the step up to the door is only drawn: the lamp over
        // it would count as inside the hut over a floor).
        let floors = model.boxes.filter { $0.kind == .floor }
        XCTAssertEqual(floors.count, 1)
        XCTAssertEqual(floors.first?.top ?? 0, 0.3, accuracy: 0.01)
        XCTAssertFalse(model.isBulb(lamp))
        // Its door hangs in the doorway: hinged on the jamb away from the window, left ajar.
        XCTAssertEqual(model.doors.map(\.name), ["DOOR_front"])
        if let d = model.doors.first {
            XCTAssertGreaterThan(d.hinge.x, lamp.position.x)
            XCTAssertEqual(d.hinge.y, 1.5, accuracy: 0.05)
            XCTAssertNotEqual(d.open, 0)
        }
        // A room inside, seen into through the doorway and the windows.
        let plan = try XCTUnwrap(model.plan)
        XCTAssertEqual(plan.rooms.map(\.name), ["shack"])
        XCTAssertEqual(plan.problems, [])
    }

    func testResearchHutModel() throws {
        // Built from the building kit (models/research_hut.py): two bays by two, 6.3 m square
        // over its piers, its door in the front's (+v) west bay.
        let model = try StructureModel.named("research-hut")
        XCTAssertGreaterThan(model.mesh.triangleCount, 15000)
        XCTAssertLessThan(model.mesh.triangleCount, 90000)
        XCTAssertGreaterThanOrEqual(model.textureSets.count, 3)     // shell, base, the lab's props (+ the fit sheet's)
        let walls = model.boxes.filter { $0.kind == .wall }
        let wlo = walls.map(\.lo).reduce(SIMD3(repeating: Double.infinity)) { pointwiseMin($0, $1) }
        let whi = walls.map(\.hi).reduce(SIMD3(repeating: -Double.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(whi.x - wlo.x, 6.3, accuracy: 0.05)
        XCTAssertEqual(whi.y - wlo.y, 6.3, accuracy: 0.05)
        // One bulb hanging in the middle of the room, lit at night.
        XCTAssertEqual(model.lamps.map(\.name), ["LAMP_lab"])
        let lamp = model.lamps[0]
        XCTAssertTrue(model.isBulb(lamp))
        XCTAssertEqual(lamp.position.z, 2.86, accuracy: 0.1)
        XCTAssertLessThan(abs(lamp.position.x), 0.5)
        // The door: in the front wall's west bay.
        XCTAssertEqual(model.doors.map(\.name), ["DOOR_lab"])
        if let d = model.doors.first {
            XCTAssertLessThan(d.hinge.x, 0)
            XCTAssertEqual(d.hinge.y, 3.0, accuracy: 0.1)
        }
        // The bench, shelf, cot and footlocker: four solid boxes, all inside the walls.
        let props = model.boxes.filter { $0.kind == .solid && $0.lo.z > 0.2 }
        XCTAssertGreaterThanOrEqual(props.count, 4)
        for b in props {
            XCTAssertGreaterThan(b.lo.x, wlo.x + 0.2)
            XCTAssertLessThan(b.hi.x, whi.x - 0.2)
            XCTAssertGreaterThan(b.lo.y, wlo.y + 0.2)
            XCTAssertLessThan(b.hi.y, whi.y - 0.2)
        }
        let plan = try XCTUnwrap(model.plan)
        XCTAssertEqual(plan.rooms.map(\.name), ["lab"])
        XCTAssertEqual(plan.problems, [])
    }

    /// The chocks and tow bar left on the apron, as built by models/chocks_towbar.py: small,
    /// flat on the floor, and with no colliders (the walker steps over them).
    func testChocksAndTowBarModel() throws {
        let model = try StructureModel.named("chocks-towbar")
        XCTAssertGreaterThan(model.mesh.triangleCount, 300)
        XCTAssertLessThan(model.mesh.triangleCount, 2000)
        XCTAssertEqual(Set(model.mesh.vertices.map(\.material)), [.paint, .steel, .galvanised, .rubber])
        XCTAssertTrue(model.colliders.isEmpty)
        XCTAssertTrue(model.lamps.isEmpty)
        let p = model.mesh.vertices.map(\.position)
        let lo = p.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1) }
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(lo.z, 0, accuracy: 0.002)
        XCTAssertLessThan(hi.z, 0.26)
        XCTAssertLessThan(max(hi.x - lo.x, hi.y - lo.y), 2.6)
        XCTAssertLessThan(max(abs(lo.x), abs(hi.x), abs(lo.y), abs(hi.y)), 1.5)
    }

    /// The wheeled fire extinguisher cart, as built by models/extinguisher_cart.py from Meshy's
    /// model: a prop's budget of triangles, drawn from its own baked maps, standing on the floor
    /// about 1.35 m tall, with one collider round it (too tall to step over).
    func testExtinguisherCartModel() throws {
        let model = try StructureModel.named("extinguisher-cart")
        XCTAssertGreaterThan(model.mesh.triangleCount, 3000)
        XCTAssertLessThan(model.mesh.triangleCount, 6000)
        XCTAssertEqual(Set(model.mesh.vertices.map(\.material)), [.textured])
        XCTAssertEqual(model.textureSets.count, 1)
        XCTAssertTrue(model.lamps.isEmpty)
        let p = model.mesh.vertices.map(\.position)
        let lo = p.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1) }
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        XCTAssertEqual(lo.z, 0, accuracy: 0.005)
        XCTAssertEqual(hi.z, 1.35, accuracy: 0.03)
        XCTAssertLessThan(max(hi.x - lo.x, hi.y - lo.y), 0.8)
        XCTAssertLessThan(abs(lo.x + hi.x), 0.02)
        XCTAssertLessThan(abs(lo.y + hi.y), 0.02)
        XCTAssertEqual(model.colliders.count, 1)
        let c = model.colliders[0]
        XCTAssertEqual(Double(c.hi.x - c.lo.x), Double(hi.x - lo.x), accuracy: 0.02)
        XCTAssertEqual(Double(c.hi.y - c.lo.y), Double(hi.y - lo.y), accuracy: 0.02)
    }

    func testStructuresNameTheirModel() throws {
        let tank = Structure(id: "fuel-tank-1", kind: "fuel-tank", x: 0, y: 0, heading: 0, elevation: 0, slope: 0,
                             zones: [], properties: ["model": "avgas-tank"])
        XCTAssertNotNil(try StructureModel(tank))
        let runway = Structure(id: "airstrip-1", kind: "airstrip", x: 0, y: 0, heading: 0, elevation: 0, slope: 0,
                               zones: [])
        XCTAssertNil(try StructureModel(runway))
    }

    /// The walker's robot macaque: every Blender object is a part, its vertices together, its
    /// pivot (node origin) at its joint and its parent the part it hangs from.
    func testRobotMacaqueParts() throws {
        let model = try StructureModel.named("robot-macaque")
        // 17 of the trunk, head and limbs, 11 finger and thumb bones a hand, 10 toe bones a foot.
        XCTAssertEqual(model.parts.count, 17 + 2 * 11 + 2 * 10)
        // The joints the hands' and feet's weight rolls over, nothing drawn on them.
        XCTAssertEqual(Set(model.joints.map(\.name)), ["l_fingers", "r_fingers", "l_toes", "r_toes"])
        XCTAssertFalse(model.parts.contains { $0.name == "battery" }, "no battery pack for now")
        XCTAssertTrue(model.boxes.isEmpty)
        // Ranges tile the vertices.
        var next = 0
        for part in model.parts.sorted(by: { $0.vertices.lowerBound < $1.vertices.lowerBound }) {
            XCTAssertEqual(part.vertices.lowerBound, next, part.name)
            XCTAssertFalse(part.vertices.isEmpty, part.name)
            next = part.vertices.upperBound
        }
        XCTAssertEqual(next, model.mesh.vertices.count)
        func part(_ name: String) throws -> StructureModel.Part {
            try XCTUnwrap(model.parts.first { $0.name == name }, name)
        }
        // Blender (x, y, z) is the structure's (u, −v, up).
        let shank = try part("l_shank")
        XCTAssertEqual(shank.pivot.x, 0.19, accuracy: 1e-4)
        XCTAssertEqual(shank.pivot.y, 0.10, accuracy: 1e-4)
        XCTAssertEqual(shank.pivot.z, 0.46, accuracy: 1e-4)
        XCTAssertEqual(shank.parent, "l_thigh")
        XCTAssertEqual(try part("l_thigh").parent, "pelvis")
        XCTAssertNil(try part("pelvis").parent)
        XCTAssertEqual(try part("head").parent, "neck")
        XCTAssertEqual(try part("r_index_1").parent, "r_hand")
        XCTAssertEqual(try part("r_index_2").parent, "r_index_1")
        XCTAssertEqual(try part("l_thumb_3").parent, "l_thumb_2")
        XCTAssertEqual(try part("l_toe1_1").parent, "l_foot")
        // The lamps on its brow are lamp glass.
        let head = try part("head")
        XCTAssertTrue(model.mesh.vertices[head.vertices].contains { $0.material == .lamp })
    }

    /// The head is the Meshy-generated one, split into flat colours: its eyes are orange lens
    /// rings lit like the LEDs (lamp_orange), round a near-black lens, and it turns about the
    /// same neck joint as before.
    func testRobotMacaqueMeshyHead() throws {
        let model = try StructureModel.named("robot-macaque")
        let head = try XCTUnwrap(model.parts.first { $0.name == "head" })
        XCTAssertEqual(head.pivot.x, 0, accuracy: 1e-4)
        XCTAssertEqual(head.pivot.y, -0.47, accuracy: 1e-4)
        XCTAssertEqual(head.pivot.z, 1.07, accuracy: 1e-4)
        let vertices = model.mesh.vertices[head.vertices]
        let orange = vertices.filter { $0.material == .lamp && $0.colour.x > 0.9 && $0.colour.y > 0.2 && $0.colour.y < 0.5 && $0.colour.z < 0.1 }
        XCTAssertGreaterThan(orange.count, 100, "orange lens rings")
        // Both eyes, either side of the midline.
        XCTAssertTrue(orange.contains { $0.position.x > 0.03 })
        XCTAssertTrue(orange.contains { $0.position.x < -0.03 })
        XCTAssertTrue(vertices.contains { $0.material == .paint && $0.colour.max() < 0.03 }, "lens")
    }

    /// The arms are one Meshy arm cut at the elbow, wrist and knuckles, each piece laid on its
    /// old bone (moved back 5 cm with the shoulder to the chest socket), and mirrored for the
    /// right: those pivots and parents, Meshy's textures.
    func testRobotMacaqueMeshyArms() throws {
        let model = try StructureModel.named("robot-macaque")
        for (s, side) in [(Float(1), "l_"), (-1, "r_")] {
            // Blender (x, y, z) is the structure's (u, −v, up).
            for (name, pivot, parent) in [("upper_arm", SIMD3<Float>(0.20 * s, -0.23, 0.966), "chest"),
                                          ("forearm", SIMD3<Float>(0.22 * s, -0.15, 0.54), side + "upper_arm"),
                                          ("hand", SIMD3<Float>(0.21 * s, -0.25, 0.13), side + "forearm")] {
                let part = try XCTUnwrap(model.parts.first { $0.name == side + name }, side + name)
                XCTAssertLessThan(simd_distance(SIMD3<Float>(part.pivot), pivot), 1e-3, part.name)
                XCTAssertEqual(part.parent, parent, part.name)
                let vertices = model.mesh.vertices[part.vertices]
                XCTAssertTexturedBy(model, vertices, "meshy_\(name.contains("arm") || name == "hand" ? "arm" : "leg")", part.name)
                // Nothing below the ground in the rest pose.
                XCTAssertGreaterThan(vertices.map(\.position.z).min() ?? -1, -0.005, part.name)
            }
            // It stands on its fingers: each one's far bone flat on the ground, the palm clear of
            // it, sloping up from the knuckles to the wrist.
            func vertices(_ name: String) throws -> ArraySlice<BuildingMesh.Vertex> {
                let part = try XCTUnwrap(model.parts.first { $0.name == side + name }, side + name)
                XCTAssertTexturedBy(model, model.mesh.vertices[part.vertices], "meshy_arm", part.name, share: 0.65)   // the rest is its joint's plain metal barrel
                return model.mesh.vertices[part.vertices]
            }
            for finger in ["index", "middle", "ring", "little"] {
                let knuckle = try XCTUnwrap(model.parts.first { $0.name == side + finger + "_1" })
                XCTAssertGreaterThan(knuckle.pivot.z, 0.03, "\(side)\(finger): knuckle up")
                XCTAssertLessThan(knuckle.pivot.z, 0.07, "\(side)\(finger): below the wrist")
                XCTAssertEqual(try vertices(finger + "_2").map(\.position.z).min() ?? 1, 0, accuracy: 0.003, "\(side)\(finger) on the ground")
            }
            XCTAssertGreaterThan(try vertices("hand").map(\.position.z).min() ?? 0, 0.01, "\(side)hand: palm clear")
            // The thumb is on the inner side.
            let thumb = try vertices("thumb_3").map { $0.position.x * s }.max() ?? 1
            let index = try vertices("index_2").map { $0.position.x * s }.min() ?? 0
            XCTAssertLessThan(thumb, index, "\(side)hand: thumb inside")
        }
    }

    /// The legs are one Meshy hind leg cut at the knee, ankle and toes, each piece on its old
    /// bone, and mirrored: old pivots and parents, Meshy's textures, the sole flat on the ground
    /// (its underside facing down) and the big toe on the inner side.
    /// The chest's neck socket is capped: no hollow ring shows behind the head.
    func testRobotMacaqueMeshyNeckCapped() throws {
        let model = try StructureModel.named("robot-macaque")
        let chest = try XCTUnwrap(model.parts.first { $0.name == "chest" })
        let cap = model.mesh.vertices[chest.vertices].filter {
            simd_length(SIMD2<Float>($0.position.x, $0.position.y + 0.294)) < 0.012 && $0.position.z > 1.14
        }
        XCTAssertFalse(cap.isEmpty, "neck socket capped")
    }

    func testRobotMacaqueMeshyLegs() throws {
        let model = try StructureModel.named("robot-macaque")
        for (s, side) in [(Float(1), "l_"), (-1, "r_")] {
            for (name, pivot, parent) in [("thigh", SIMD3<Float>(0.16 * s, 0.26, 0.80), "pelvis"),
                                          ("shank", SIMD3<Float>(0.19 * s, 0.10, 0.46), side + "thigh"),
                                          ("foot", SIMD3<Float>(0.18 * s, 0.34, 0.13), side + "shank")] {
                let part = try XCTUnwrap(model.parts.first { $0.name == side + name }, side + name)
                XCTAssertLessThan(simd_distance(SIMD3<Float>(part.pivot), pivot), 1e-3, part.name)
                XCTAssertEqual(part.parent, parent, part.name)
                let vertices = model.mesh.vertices[part.vertices]
                XCTAssertTexturedBy(model, vertices, "meshy_\(name.contains("arm") || name == "hand" ? "arm" : "leg")", part.name)
                XCTAssertGreaterThan(vertices.map(\.position.z).min() ?? -1, -0.005, part.name)
            }
            let foot = try XCTUnwrap(model.parts.first { $0.name == side + "foot" })
            let sole = model.mesh.vertices[foot.vertices].filter { $0.position.z < 0.012 }
            XCTAssertGreaterThan(sole.count, 30, "\(side)foot: flat sole")
            XCTAssertGreaterThan(sole.filter { $0.normal.z < -0.7 }.count, sole.count / 3, "\(side)foot: sole faces down")
            // Each toe reaches ahead of its root, its tip on the ground; the big toe (the first)
            // furthest to the inside.
            var inmost: [Float] = []
            for toe in 1...5 {
                let root = try XCTUnwrap(model.parts.first { $0.name == "\(side)toe\(toe)_1" })
                let tip = try XCTUnwrap(model.parts.first { $0.name == "\(side)toe\(toe)_2" })
                XCTAssertEqual(root.parent, side + "foot")
                XCTAssertEqual(tip.parent, root.name)
                let vertices = model.mesh.vertices[tip.vertices]
                XCTAssertTexturedBy(model, vertices, "meshy_leg", tip.name, share: 0.7)
                XCTAssertEqual(vertices.map(\.position.z).min() ?? 1, 0.002, accuracy: 0.004, "\(tip.name) on the ground")
                XCTAssertLessThan(tip.pivot.y, root.pivot.y, "\(tip.name) ahead")
                inmost.append(vertices.map { $0.position.x * s }.min() ?? 0)
            }
            XCTAssertEqual(inmost.min(), inmost.first, "\(side)foot: big toe inside")
        }
    }

    /// The torso is the Meshy-generated one, cut at the old joints into pelvis, abdomen and
    /// chest: each its old pivot and parent, each drawn from Meshy's own textures.
    func testRobotMacaqueMeshyTorso() throws {
        let model = try StructureModel.named("robot-macaque")
        for (name, pivot, parent) in [("pelvis", SIMD3<Float>(0, 0.27, 0.82), nil),
                                      ("abdomen", SIMD3<Float>(0, 0.17, 0.86), "pelvis"),
                                      ("chest", SIMD3<Float>(0, -0.09, 0.90), "abdomen")] as [(String, SIMD3<Float>, String?)] {
            let part = try XCTUnwrap(model.parts.first { $0.name == name }, name)
            XCTAssertLessThan(simd_distance(SIMD3<Float>(part.pivot), pivot), 1e-4, name)
            XCTAssertEqual(part.parent, parent, name)
            let vertices = model.mesh.vertices[part.vertices]
            XCTAssertTexturedBy(model, vertices, "meshy_torso", name)
        }
    }
}

/// A part drawn from its Meshy group's textures (models/meshy_textures.py): nearly all of its
/// vertices textured by the set named `set`, which reads base colour, normal and metal-rough maps.
func XCTAssertTexturedBy(_ model: StructureModel, _ vertices: ArraySlice<BuildingMesh.Vertex>, _ set: String,
                         _ name: String, share: Double = 0.9, file: StaticString = #filePath, line: UInt = #line) {
    let textured = vertices.filter { $0.material == .textured }
    XCTAssertGreaterThan(Double(textured.count) / Double(max(vertices.count, 1)), share, "\(name): textured", file: file, line: line)
    let sets = Set(textured.map(\.textureSet))
    XCTAssertEqual(sets.map { model.textureSets[$0].name }, [set], name, file: file, line: line)
    if let k = sets.first {
        let s = model.textureSets[k]
        XCTAssertNotNil(s.baseColor, name, file: file, line: line)
        XCTAssertNotNil(s.normal, name, file: file, line: line)
        XCTAssertNotNil(s.metallicRoughness, name, file: file, line: line)
    }
    // Texture coordinates inside Meshy's atlas.
    XCTAssertTrue(textured.allSatisfy { $0.texcoord.x >= -0.01 && $0.texcoord.x <= 1.01 && $0.texcoord.y >= -0.01 && $0.texcoord.y <= 1.01 },
                  name, file: file, line: line)
}
