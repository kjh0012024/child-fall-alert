package org.fallalert.demo

import org.json.JSONArray

enum class PoseMode(val label: String, val provider: String?, private val prefix: String) {
    CPU("CPU", null, ""),
    NNAPI("NNAPI", "NnapiExecutionProvider", "nnapi."),
    NNAPI_FP16("NNAPI FP16", "NnapiExecutionProvider", "nnapi_fp16."),
    XNNPACK("XNNPACK", "XnnpackExecutionProvider", "xnnpack."),
    SERVER("PC 서버", null, "server.");

    fun reportKey(people: Int) = "${prefix}people$people"
}

// Kernel events are proof of dispatch. Provider registration or session initialization alone isn't.
internal fun hasProviderKernel(trace: String, provider: String): Boolean {
    val events = JSONArray(trace)
    return (0 until events.length()).any { i ->
        val event = events.optJSONObject(i)
        event != null && event.optString("cat") == "Node" && event.optString("name").endsWith("_kernel_time") &&
            event.optJSONObject("args")?.optString("provider").equals(provider, ignoreCase = true)
    }
}
