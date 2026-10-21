using System.Buffers.Binary;

namespace Guardian.APP.Core.Photos;

/// <summary>
/// Odczyt znacznika orientacji EXIF (0x0112) wprost z bajtów JPEG. Aparaty telefonów zapisują zdjęcie „na boku”
/// i tylko w EXIF zaznaczają obrót — bez tej informacji twarz na zdjęciu leży poziomo i detektor jej nie znajduje.
/// Własny parser zamiast <c>Android.Media.ExifInterface</c>, który dla strumienia w pamięci potrafił po cichu
/// zwrócić „brak obrotu”.
/// </summary>
public static class JpegOrientation
{
    private const ushort OrientationTag = 0x0112;

    /// <summary>Wartość EXIF 1–8 (1 = bez zmian); 1 także dla plików bez EXIF lub uszkodzonych.</summary>
    public static int Read(ReadOnlySpan<byte> jpeg)
    {
        try
        {
            return ReadCore(jpeg);
        }
        catch (ArgumentOutOfRangeException)
        {
            return 1; // ucięty lub uszkodzony plik
        }
    }

    /// <summary>Obrót w stopniach (zgodnie z ruchem wskazówek zegara) potrzebny, by zdjęcie stało prosto.</summary>
    public static int RotationDegrees(int orientation) => orientation switch
    {
        3 or 4 => 180,
        5 or 6 => 90,
        7 or 8 => 270,
        _ => 0,
    };

    /// <summary>Orientacje 2, 4, 5, 7 to dodatkowo lustrzane odbicie w poziomie (np. przedni aparat).</summary>
    public static bool IsMirrored(int orientation) => orientation is 2 or 4 or 5 or 7;

    private static int ReadCore(ReadOnlySpan<byte> data)
    {
        if (data.Length < 4 || data[0] != 0xFF || data[1] != 0xD8)
            return 1;

        var pos = 2;
        while (pos + 4 <= data.Length)
        {
            if (data[pos] != 0xFF)
                return 1;
            var marker = data[pos + 1];
            if (marker == 0xFF) // bajty wypełnienia
            {
                pos++;
                continue;
            }
            if (marker is 0xDA or 0xD9) // początek danych obrazu / koniec pliku — EXIF jest wcześniej
                return 1;

            var length = BinaryPrimitives.ReadUInt16BigEndian(data[(pos + 2)..]);
            var segment = data.Slice(pos + 4, length - 2);
            if (marker == 0xE1 && segment.Length > 14 && segment[..6].SequenceEqual("Exif\0\0"u8))
                return FromTiff(segment[6..]);
            pos += 2 + length;
        }
        return 1;
    }

    private static int FromTiff(ReadOnlySpan<byte> tiff)
    {
        var little = tiff[0] == 'I' && tiff[1] == 'I';
        if (!little && !(tiff[0] == 'M' && tiff[1] == 'M'))
            return 1;

        var ifd = (int)U32(tiff, 4, little);
        var count = U16(tiff, ifd, little);
        for (var i = 0; i < count; i++)
        {
            var entry = ifd + 2 + i * 12;
            if (U16(tiff, entry, little) == OrientationTag)
            {
                var value = U16(tiff, entry + 8, little);
                return value is >= 1 and <= 8 ? value : 1;
            }
        }
        return 1;
    }

    private static ushort U16(ReadOnlySpan<byte> s, int at, bool little) =>
        little ? BinaryPrimitives.ReadUInt16LittleEndian(s[at..]) : BinaryPrimitives.ReadUInt16BigEndian(s[at..]);

    private static uint U32(ReadOnlySpan<byte> s, int at, bool little) =>
        little ? BinaryPrimitives.ReadUInt32LittleEndian(s[at..]) : BinaryPrimitives.ReadUInt32BigEndian(s[at..]);
}
