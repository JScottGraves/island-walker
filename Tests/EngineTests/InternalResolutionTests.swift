import XCTest
@testable import Engine

/// The frame is drawn at no more than a fixed number of pixels, whatever the display's size and
/// scale factor, so a Retina screen costs what a 1440p one does.
final class InternalResolutionTests: XCTestCase {
    let budget = 2560 * 1440

    func testSmallerDrawablesAreDrawnAtTheirOwnSize() {
        XCTAssertTrue(TerrainRenderer.internalSize(width: 1920, height: 1080, maxPixels: budget) == (1920, 1080))
        XCTAssertTrue(TerrainRenderer.internalSize(width: 2560, height: 1440, maxPixels: budget) == (2560, 1440))
    }

    func testNoBudgetKeepsTheDrawableSize() {
        XCTAssertTrue(TerrainRenderer.internalSize(width: 6016, height: 3384, maxPixels: nil) == (6016, 3384))
    }

    func testRetinaDrawableIsScaledToTheBudgetKeepingItsShape() {
        // The M3 MacBook Pro's built-in screen, a full-screen window at 2x.
        let s = TerrainRenderer.internalSize(width: 3024, height: 1964, maxPixels: budget)
        XCTAssertLessThanOrEqual(s.width * s.height, budget)
        XCTAssertGreaterThan(s.width * s.height, budget * 98 / 100)
        XCTAssertEqual(Double(s.width) / Double(s.height), 3024.0 / 1964.0, accuracy: 0.002)
    }

    func testA5KDrawableLandsOnAbout1440p() {
        let s = TerrainRenderer.internalSize(width: 5120, height: 2880, maxPixels: budget)
        XCTAssertTrue(s == (2560, 1440), "\(s)")
    }

    func testDegenerateSizesStayAtLeastOnePixel() {
        let s = TerrainRenderer.internalSize(width: 100_000, height: 1, maxPixels: budget)
        XCTAssertGreaterThanOrEqual(s.height, 1)
        XCTAssertLessThanOrEqual(s.width * s.height, budget)
    }
}

/// The title bar's GPU time: with two frames queued (a 120 Hz screen the GPU can't keep up
/// with), a frame's command buffer starts before the one ahead of it ends; only the time after
/// that end is this frame's own.
final class FrameGPUTimeTests: XCTestCase {
    func testAFrameAloneCountsFromStartToEnd() {
        XCTAssertEqual(TerrainRenderer.frameGPUSeconds(start: 1.0, end: 1.018, previousEnd: 0.99), 0.018, accuracy: 1e-9)
    }

    func testOverlapWithThePreviousFrameIsNotCountedTwice() {
        // Started 20 ms before the frame ahead finished: 38 ms start to end, 18 ms its own.
        XCTAssertEqual(TerrainRenderer.frameGPUSeconds(start: 1.0, end: 1.038, previousEnd: 1.020), 0.018, accuracy: 1e-9)
    }
}
