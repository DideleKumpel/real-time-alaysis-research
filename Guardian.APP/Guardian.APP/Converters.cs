using System.Globalization;

namespace Guardian.APP;

/// <summary>Odwrócenie wartości logicznej w wiązaniach (np. „pokaż, gdy NIE trwa ładowanie”).</summary>
public sealed class InvertedBoolConverter : IValueConverter
{
    public object Convert(object? value, Type targetType, object? parameter, CultureInfo culture) => value is not true;

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => value is not true;
}
