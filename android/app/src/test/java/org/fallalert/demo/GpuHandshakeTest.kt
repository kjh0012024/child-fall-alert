package org.fallalert.demo

import org.json.JSONObject
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GpuHandshakeTest {
    @Test fun requiresVerifiedDeviceBeforeSendingFrames() {
        val reply = JSONObject().put("ready", true)
        assertFalse(gpuReady(reply))
        assertFalse(gpuReady(reply.put("device", "cpu")))
        assertTrue(gpuReady(reply.put("device", "cuda")))
        assertFalse(gpuReady(reply.put("ready", false)))
    }
}
