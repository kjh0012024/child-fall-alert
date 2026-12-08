package org.fallalert.demo

import android.content.Context
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], manifest = Config.NONE)
class PoseModeTest {
    @Test fun requiresAnExecutedNnapiKernel() {
        fun event(provider: String, name: String = "op_kernel_time") =
            """{"cat":"Node","name":"$name","args":{"provider":"$provider"}}"""
        fun hasNnapiKernel(trace: String) = hasProviderKernel(trace, PoseMode.NNAPI.provider!!)
        val xnnTrace = "[${event("XnnpackExecutionProvider")}]"
        assertTrue(hasProviderKernel(xnnTrace, PoseMode.XNNPACK.provider!!))
        assertFalse(hasNnapiKernel(xnnTrace))
        assertFalse(hasNnapiKernel("[]"))
        assertFalse(hasNnapiKernel("[${event("CPUExecutionProvider")}]"))
        assertFalse(hasNnapiKernel("[${event("NnapiExecutionProvider", "init")}]"))
        assertTrue(hasNnapiKernel("[${event("CPUExecutionProvider")},${event("NnapiExecutionProvider")}]"))
    }

    @Test fun allCellsPersistIndependentlyAndInterruptedRetestKeepsPreviousResult() {
        val prefs = RuntimeEnvironment.getApplication().getSharedPreferences("mode-test", Context.MODE_PRIVATE)
        prefs.edit().putString("people0", "v0.6 baseline").commit()
        val bench = CameraBenchmark(prefs)
        assertEquals("v0.6 baseline", bench.reports[PoseMode.CPU.reportKey(0)])
        for (mode in PoseMode.entries.reversed()) for (n in listOf(0, 1, 3)) {
            bench.start(n, mode)
            val run = bench.run!!
            repeat(if (mode == PoseMode.CPU) 15 else 30) {
                run.record(run.start + it, n, FrameTiming(1, 1, 1, 1, 5, 0))
            }
            bench.tick(run.end)
            if (mode == PoseMode.NNAPI) assertEquals("v0.6 baseline", bench.reports["people0"])
        }
        bench.start(1, PoseMode.NNAPI)
        bench.stop()
        val saved = CameraBenchmark(prefs).reports
        assertEquals(15, saved.size)
        for (n in listOf(0, 1, 3)) {
            assertTrue(saved[PoseMode.NNAPI.reportKey(n)]!!.contains("30프레임"))
            assertTrue(saved[PoseMode.CPU.reportKey(n)]!!.contains("15프레임"))
        }
    }
}

