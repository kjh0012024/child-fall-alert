package org.fallalert.demo;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.util.Arrays;
import java.util.Random;
import javax.imageio.ImageIO;
import org.junit.Test;

public class FastRgbPngTest {
    @Test public void consecutiveFramesPreserveAllRgbValuesAndFitServerLimit() throws Exception {
        int size = 640;
        Random random = new Random(7);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        try (FastRgbPng encoder = new FastRgbPng(size, size)) {
            int[] pixels = encoder.getPixels();
            for (int i = 0; i < pixels.length; i++) pixels[i] = random.nextInt() | 0xff000000;
            for (int frame = 0; frame < 2; frame++) {
                if (frame == 1) Arrays.fill(pixels, 0xff727272);
                encoder.encode(output);
                assertTrue(output.size() > 0 && output.size() <= 2_000_000);
                BufferedImage image = ImageIO.read(new ByteArrayInputStream(output.toByteArray()));
                assertEquals(size, image.getWidth());
                assertEquals(size, image.getHeight());
                assertArrayEquals(pixels, image.getRGB(0, 0, size, size, null, 0, size));
            }
        }
    }
}
