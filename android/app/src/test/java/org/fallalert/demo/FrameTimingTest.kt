package org.fallalert.demo

import org.junit.Assert.*
import org.junit.Test

class FrameTimingTest {
    private val a = FrameTiming(1_000_000, 50_000_000, 2_000_000, 6_000_000, 60_000_000, 1)

    @Test fun fpsIncludesIdleTimeAndForgetsOldResults() {
        val recent = RecentFps()
        assertNull(recent.fps(0))
        recent.frame(10_000)
        recent.frame(10_500)
        recent.frame(11_000)
        assertEquals(2.0, recent.fps(11_000)!!, 0.0001)
        assertEquals(0.4, recent.fps(15_000)!!, 0.0001)
        assertEquals(0.0, recent.fps(16_000)!!, 0.0001)
    }

    @Test fun halfOpenThirtySecondRunIncludesMismatchesAndZeroWindowFrames() {
        val run = BenchmarkRun(3, 1000)
        run.record(999, 3, a)
        repeat(30) {
            run.record(1000L + it * 1000L, if (it < 29) 3 else 2,
                if (it < 15) a else a.copy(classify = 0, windows = 0))
        }
        run.record(31_000, 3, a)
        val result = run.report()
        assertEquals(30, run.frames)
        for (s in listOf("1.0 FPS", "29/30", "분류 15회", "낙상 분류 3.0", "전체 60.0")) {
            assertTrue(result, result.contains(s))
        }
    }

    @Test fun serverReportAveragesConversionPartsAcrossFrames() {
        val run = BenchmarkRun(1, 0, PoseMode.SERVER)
        run.record(10, 1, a.copy(conversion = 20_000_000, breakdown = ConversionTiming(
            2_000_000, 4_000_000, 6_000_000, 5_000_000)))
        run.record(20, 1, a.copy(conversion = 10_000_000, breakdown = ConversionTiming(
            2_000_000, 2_000_000, 2_000_000, 3_000_000)))
        for (part in listOf("변환 15.0", "이미지화 2.0", "회전 3.0", "크기 조정 4.0",
                            "PNG 압축 4.0", "정리/복사 2.0")) {
            assertTrue(run.report(), run.report().contains(part))
        }
    }

    @Test fun stalledRunHasZeroFpsWithoutInventingTimings() {
        val result = BenchmarkRun(0, 0).report()
        assertTrue(result.contains("0.0 FPS"))
        assertTrue(result.contains("단계 시간 표본 없음"))
    }
}
