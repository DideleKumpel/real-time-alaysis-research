using Android.Graphics;
using Android.Media;
using Guardian.APP.Services;
using AndroidColor = Android.Graphics.Color;
using AndroidFaceDetector = Android.Media.FaceDetector;

namespace Guardian.APP.Platforms.Android;

/// <summary>
/// Zdjęcie twarzy z aparatu lub galerii: obrót wg EXIF, skalowanie do 1600 px, JPEG 85% (ponowne kodowanie usuwa
/// metadane EXIF, w tym GPS) oraz kontrola jakości wbudowanym detektorem twarzy Androida (bez dodatkowych bibliotek):
/// dokładnie jedna twarz, odpowiednia wielkość, wystarczająca jasność. Ostateczną ocenę robi stacja.
/// </summary>
public sealed class FacePhotoProcessor : IFacePhotoProcessor
{
    private const int MaxSide = 1600;
    private static readonly int[] DetectionWidths = [640, 400, 256]; // detektor działa na mniejszych kopiach
    private const float MinFaceWidthRatio = 0.25f; // twarz ≈ 2,5 × odległość oczu
    private const float MinConfidence = 0.3f;
    private const int MinBrightness = 45;          // średnia jasność 0–255

    public Task<FacePhoto> ProcessAsync(FileResult photo) => Task.Run(async () =>
    {
        byte[] original;
        await using (var stream = await photo.OpenReadAsync())
        using (var memory = new MemoryStream())
        {
            await stream.CopyToAsync(memory);
            original = memory.ToArray();
        }

        // Android zwraca TEN SAM obiekt, gdy przekształcenie niczego nie zmienia (np. skalowanie do tego samego rozmiaru),
        // więc każdą bitmapę zwalniamy dokładnie raz, na końcu.
        var bitmaps = new List<Bitmap>();
        try
        {
            var bitmap = Track(bitmaps, Decode(original) ?? throw new InvalidOperationException("Nie można odczytać zdjęcia."));
            var upright = Track(bitmaps, Rotate(bitmap, ReadOrientation(original)));
            var scaled = Track(bitmaps, ScaleDown(upright, MaxSide));

            var check = CheckQuality(scaled, bitmaps);
            using var output = new MemoryStream();
            scaled.Compress(Bitmap.CompressFormat.Jpeg!, 85, output);
            return new FacePhoto(output.ToArray(), check?.Message, check?.CanSendAnyway ?? false);
        }
        finally
        {
            foreach (var bitmap in bitmaps.Distinct())
                bitmap.Dispose();
        }
    });

    private static Bitmap Track(List<Bitmap> bitmaps, Bitmap bitmap)
    {
        if (!bitmaps.Any(b => ReferenceEquals(b, bitmap)))
            bitmaps.Add(bitmap);
        return bitmap;
    }

    private static Bitmap? Decode(byte[] data)
    {
        var bounds = new BitmapFactory.Options { InJustDecodeBounds = true };
        BitmapFactory.DecodeByteArray(data, 0, data.Length, bounds);
        var sample = 1;
        while (Math.Max(bounds.OutWidth, bounds.OutHeight) / (sample * 2) >= MaxSide)
            sample *= 2;
        return BitmapFactory.DecodeByteArray(data, 0, data.Length, new BitmapFactory.Options { InSampleSize = sample });
    }

    private static int ReadOrientation(byte[] data)
    {
        try
        {
            using var exif = new ExifInterface(new MemoryStream(data));
            return exif.GetAttributeInt(ExifInterface.TagOrientation, (int)Orientation.Normal);
        }
        catch (Exception)
        {
            return (int)Orientation.Normal;
        }
    }

    /// <summary>Aparat zapisuje obrót tylko w EXIF; dekoder go ignoruje, więc obracamy ręcznie.</summary>
    private static Bitmap Rotate(Bitmap bitmap, int orientation)
    {
        var degrees = (Orientation)orientation switch
        {
            Orientation.Rotate90 => 90,
            Orientation.Rotate180 => 180,
            Orientation.Rotate270 => 270,
            _ => 0,
        };
        if (degrees == 0)
            return bitmap;
        using var matrix = new Matrix();
        matrix.PostRotate(degrees);
        return Bitmap.CreateBitmap(bitmap, 0, 0, bitmap.Width, bitmap.Height, matrix, true)!;
    }

    private static Bitmap ScaleDown(Bitmap bitmap, int maxSide)
    {
        var scale = (float)maxSide / Math.Max(bitmap.Width, bitmap.Height);
        if (scale >= 1)
            return bitmap;
        return Bitmap.CreateScaledBitmap(bitmap, (int)(bitmap.Width * scale), (int)(bitmap.Height * scale), true)!;
    }

    /// <summary>
    /// Null = zdjęcie nadaje się do wysłania; w przeciwnym razie podpowiedź dla użytkownika. Wbudowany detektor Androida
    /// jest prosty i bywa zawodny (grzywka, słuchawki, duża twarz w kadrze), dlatego „brak twarzy” i „za mała twarz”
    /// to tylko ostrzeżenia — użytkownik może wysłać zdjęcie mimo to, a ostateczną ocenę robi stacja.
    /// </summary>
    private static FaceCheck? CheckQuality(Bitmap bitmap, List<Bitmap> bitmaps)
    {
        var preview = Track(bitmaps, ScaleToWidth(bitmap, DetectionWidths[0]));
        if (AverageBrightness(preview) < MinBrightness)
            return new FaceCheck("Zdjęcie jest za ciemne — przejdź w lepiej oświetlone miejsce.", false);

        // Detektor szuka twarzy w ograniczonym zakresie rozmiarów, więc próbujemy kilku skal (duża twarz → mniejszy obraz).
        foreach (var targetWidth in DetectionWidths)
        {
            var small = Track(bitmaps, ScaleToWidth(bitmap, targetWidth));
            var rgb565 = Track(bitmaps, small.Copy(Bitmap.Config.Rgb565!, false)!);
            var faces = new AndroidFaceDetector.Face[3];
            var found = new AndroidFaceDetector(small.Width, small.Height, faces.Length).FindFaces(rgb565, faces);
            var confident = faces.Take(found).Where(f => f is not null && f.Confidence() >= MinConfidence).ToList();

            if (confident.Count > 1)
                return new FaceCheck("Na zdjęciu jest więcej niż jedna osoba — zrób zdjęcie tylko swojej twarzy.", false);
            if (confident.Count == 1)
                return confident[0].EyesDistance() * 2.5f < small.Width * MinFaceWidthRatio
                    ? new FaceCheck("Twarz wydaje się za mała — najlepiej podejdź bliżej aparatu.", true)
                    : null;
        }

        return new FaceCheck("Telefon nie wykrył twarzy na zdjęciu (spójrz prosto w obiektyw, bez okularów przeciwsłonecznych i maseczki).", true);
    }

    /// <summary>Detektor wymaga RGB_565 i parzystej szerokości.</summary>
    private static Bitmap ScaleToWidth(Bitmap bitmap, int targetWidth)
    {
        var width = Math.Min(targetWidth, bitmap.Width) & ~1;
        var height = (int)(bitmap.Height * (width / (float)bitmap.Width));
        return Bitmap.CreateScaledBitmap(bitmap, width, height, true)!;
    }

    private sealed record FaceCheck(string Message, bool CanSendAnyway);

    private static int AverageBrightness(Bitmap bitmap)
    {
        const int step = 8;
        long sum = 0, count = 0;
        for (var y = 0; y < bitmap.Height; y += step)
        for (var x = 0; x < bitmap.Width; x += step)
        {
            var pixel = bitmap.GetPixel(x, y);
            sum += (AndroidColor.GetRedComponent(pixel) * 299 + AndroidColor.GetGreenComponent(pixel) * 587 + AndroidColor.GetBlueComponent(pixel) * 114) / 1000;
            count++;
        }
        return count == 0 ? 0 : (int)(sum / count);
    }
}
