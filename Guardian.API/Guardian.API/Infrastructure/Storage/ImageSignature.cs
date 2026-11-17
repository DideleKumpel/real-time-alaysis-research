namespace Guardian.API.Infrastructure.Storage;

/// <summary>Typ obrazu rozpoznany po sygnaturze pliku (magic bytes), a nie po deklarowanym Content-Type.</summary>
public static class ImageSignature
{
    private static readonly byte[] Jpeg = [0xFF, 0xD8, 0xFF];
    private static readonly byte[] Png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    /// <summary>Zwraca (content type, rozszerzenie) albo null. Strumień wraca na początek.</summary>
    public static (string ContentType, string Extension)? Detect(Stream stream)
    {
        var header = new byte[Png.Length];
        var read = stream.ReadAtLeast(header, header.Length, throwOnEndOfStream: false);
        stream.Seek(0, SeekOrigin.Begin);

        var bytes = header.AsSpan(0, read);
        if (bytes.StartsWith(Jpeg))
            return ("image/jpeg", "jpg");
        if (bytes.StartsWith(Png))
            return ("image/png", "png");
        return null;
    }
}
