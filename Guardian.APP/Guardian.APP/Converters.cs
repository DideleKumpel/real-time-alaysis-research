using System.Globalization;

namespace Guardian.APP;

/// <summary>Odwrócenie wartości logicznej w wiązaniach (np. „pokaż, gdy NIE trwa ładowanie”).</summary>
public sealed class InvertedBoolConverter : IValueConverter
{
    public object Convert(object? value, Type targetType, object? parameter, CultureInfo culture) => value is not true;

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => value is not true;
}

/// <summary>True, gdy tekst nie jest pusty (puste etykiety nie zajmują wtedy miejsca w układzie).</summary>
public sealed class NotEmptyConverter : IValueConverter
{
    public object Convert(object? value, Type targetType, object? parameter, CultureInfo culture) => !string.IsNullOrWhiteSpace(value as string);

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}

/// <summary>Wartość enuma jako liczba — np. numer kolumny siatki dla kolejnych opcji (przełącznik motywu).</summary>
public sealed class EnumIndexConverter : IValueConverter
{
    public object Convert(object? value, Type targetType, object? parameter, CultureInfo culture) => value is Enum e ? System.Convert.ToInt32(e) : 0;

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}

/// <summary>True, gdy wartość jest ustawiona (np. pokaż odtwarzacz dopiero po pobraniu adresu nagrania).</summary>
public sealed class NotNullConverter : IValueConverter
{
    public object Convert(object? value, Type targetType, object? parameter, CultureInfo culture) => value is not null;

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}
