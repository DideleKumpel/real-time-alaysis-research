using Guardian.APP.Core.Photos;

namespace Guardian.APP.Core.Tests;

public sealed class JpegOrientationTests
{
    /// <summary>Minimalny JPEG: SOI, opcjonalny segment APP0 (JFIF), APP1 z EXIF (jeden wpis w IFD0), SOS.</summary>
    private static byte[] Jpeg(ushort? orientation, bool littleEndian, bool withJfif = false)
    {
        var bytes = new List<byte> { 0xFF, 0xD8 };
        if (withJfif)
            bytes.AddRange([0xFF, 0xE0, 0x00, 0x07, (byte)'J', (byte)'F', (byte)'I', (byte)'F', 0x00]);

        if (orientation is { } value)
        {
            byte[] U16(ushort v) => littleEndian ? [(byte)v, (byte)(v >> 8)] : [(byte)(v >> 8), (byte)v];
            byte[] U32(uint v) => littleEndian
                ? [(byte)v, (byte)(v >> 8), (byte)(v >> 16), (byte)(v >> 24)]
                : [(byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v];

            var tiff = new List<byte>();
            tiff.AddRange(littleEndian ? "II"u8.ToArray() : "MM"u8.ToArray());
            tiff.AddRange(U16(42));
            tiff.AddRange(U32(8));                   // IFD0 zaraz po nagłówku
            tiff.AddRange(U16(2));                   // dwa wpisy: inny znacznik i orientacja
            tiff.AddRange([.. U16(0x010F), .. U16(2), .. U32(1), .. U32(0)]); // Make (pomijany)
            tiff.AddRange([.. U16(0x0112), .. U16(3), .. U32(1), .. U16(value), 0, 0]);
            tiff.AddRange(U32(0));

            var payload = "Exif\0\0"u8.ToArray().Concat(tiff).ToArray();
            var length = payload.Length + 2;
            bytes.AddRange([0xFF, 0xE1, (byte)(length >> 8), (byte)length]);
            bytes.AddRange(payload);
        }

        bytes.AddRange([0xFF, 0xDA, 0x00, 0x02, 0x00, 0xFF, 0xD9]);
        return [.. bytes];
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReadsOrientation_BothByteOrders(bool littleEndian)
    {
        Assert.Equal(6, JpegOrientation.Read(Jpeg(6, littleEndian)));
        Assert.Equal(3, JpegOrientation.Read(Jpeg(3, littleEndian, withJfif: true)));
    }

    [Fact]
    public void NoExif_OrNotJpeg_OrTruncated_MeansNormal()
    {
        Assert.Equal(1, JpegOrientation.Read(Jpeg(null, true)));
        Assert.Equal(1, JpegOrientation.Read("\x89PNG"u8));
        Assert.Equal(1, JpegOrientation.Read(Jpeg(6, true)[..20]));
        Assert.Equal(1, JpegOrientation.Read(Jpeg(42, true))); // wartość spoza 1–8
    }

    [Theory]
    [InlineData(1, 0, false)]
    [InlineData(3, 180, false)]
    [InlineData(6, 90, false)]   // typowe zdjęcie pionowe z telefonu
    [InlineData(8, 270, false)]
    [InlineData(5, 90, true)]
    [InlineData(2, 0, true)]
    public void MapsToRotationAndMirror(int orientation, int degrees, bool mirrored)
    {
        Assert.Equal(degrees, JpegOrientation.RotationDegrees(orientation));
        Assert.Equal(mirrored, JpegOrientation.IsMirrored(orientation));
    }
}
