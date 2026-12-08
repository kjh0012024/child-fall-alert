package org.fallalert.demo

import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.util.zip.CRC32
import java.util.zip.Deflater

/** Lossless RGB PNG encoder for the opaque, letterboxed pose input. Reused for one camera session. */
internal class FastRgbPng(private val width: Int, private val height: Int) : AutoCloseable {
    val pixels = IntArray(width * height)
    private val scanlines = ByteArray(height * (1 + width * 3))
    private val deflater = Deflater(Deflater.BEST_SPEED)
    private val chunk = ByteArray(64 * 1024)
    private val crc = CRC32()
    private val header = ByteArrayOutputStream(13).also {
        DataOutputStream(it).apply {
            writeInt(width)
            writeInt(height)
            write(byteArrayOf(8, 2, 0, 0, 0)) // 8-bit RGB, standard compression/filter, no interlace
        }
    }.toByteArray()

    fun encode(dest: ByteArrayOutputStream) {
        var src = 0
        var pos = 0
        repeat(height) {
            scanlines[pos++] = 1 // PNG Sub predicts each channel from its left neighbour.
            var left = 0
            repeat(width) {
                val pixel = pixels[src++]
                scanlines[pos++] = ((pixel ushr 16) - (left ushr 16)).toByte()
                scanlines[pos++] = ((pixel ushr 8) - (left ushr 8)).toByte()
                scanlines[pos++] = (pixel - left).toByte()
                left = pixel
            }
        }
        dest.reset()
        val out = DataOutputStream(dest)
        out.writeLong(0x89504e470d0a1a0aUL.toLong())
        writeChunk(out, IHDR, header, header.size)
        deflater.reset()
        deflater.setInput(scanlines)
        deflater.finish()
        while (!deflater.finished()) {
            val size = deflater.deflate(chunk)
            if (size > 0) writeChunk(out, IDAT, chunk, size)
        }
        writeChunk(out, IEND, chunk, 0)
    }

    private fun writeChunk(out: DataOutputStream, type: ByteArray, data: ByteArray, size: Int) {
        crc.reset()
        crc.update(type)
        crc.update(data, 0, size)
        out.writeInt(size)
        out.write(type)
        out.write(data, 0, size)
        out.writeInt(crc.value.toInt())
    }

    override fun close() = deflater.end()

    private companion object {
        val IHDR = "IHDR".toByteArray(Charsets.US_ASCII)
        val IDAT = "IDAT".toByteArray(Charsets.US_ASCII)
        val IEND = "IEND".toByteArray(Charsets.US_ASCII)
    }
}
