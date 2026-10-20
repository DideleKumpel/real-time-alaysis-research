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
    private const int DetectionWidth = 640;       // detektor działa na mniejszej kopii (szybkość)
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

            var problem = CheckQuality(scaled, bitmaps);
            using var output = new MemoryStream();
            scaled.Compress(Bitmap.CompressFormat.Jpeg!, 85, output);
            return new FacePhoto(output.ToArray(), problem);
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

    /// <summary>Null = zdjęcie nadaje się do wysłania; w przeciwnym razie podpowiedź dla użytkownika.</summary>
    private static string? CheckQuality(Bitmap bitmap, List<Bitmap> bitmaps)
    {
        // Detektor wymaga RGB_565 i parzystej szerokości.
        var width = Math.Min(DetectionWidth, bitmap.Width) & ~1;
        var height = (int)(bitmap.Height * (width / (float)bitmap.Width));
        var small = Track(bitmaps, Bitmap.CreateScaledBitmap(bitmap, width, height, true)!);
        var rgb565 = Track(bitmaps, small.Copy(Bitmap.Config.Rgb565!, false)!);

        if (AverageBrightness(small) < MinBrightness)
            return "Zdjęcie jest za ciemne — przejdź w lepiej oświetlone miejsce.";

        var faces = new AndroidFaceDetector.Face[3];
        var found = new AndroidFaceDetector(width, height, faces.Length).FindFaces(rgb565, faces);
        var confident = faces.Take(found).Where(f => f is not null && f.Confidence() >= MinConfidence).ToList();

        return confident.Count switch
        {
            0 => "Nie wykryto twarzy — spójrz prosto w obiektyw, bez okularów przeciwsłonecznych i maseczki.",
            > 1 => "Na zdjęciu jest więcej niż jedna osoba — zrób zdjęcie tylko swojej twarzy.",
            _ when confident[0].EyesDistance() * 2.5f < width * MinFaceWidthRatio => "Twarz jest za mała — podejdź bliżej aparatu.",
            _ => null,
        };
    }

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
