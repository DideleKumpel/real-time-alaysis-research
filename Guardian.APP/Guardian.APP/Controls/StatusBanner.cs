namespace Guardian.APP.Controls;

public enum BannerKind
{
    Error,
    Success,
    Warning,
    Info,
}

/// <summary>
/// Komunikat z ikoną (błąd, sukces, ostrzeżenie, informacja). Widoczny tylko, gdy <see cref="Text"/> nie jest pusty,
/// więc wystarczy powiązać go z np. <c>ErrorMessage</c>.
/// </summary>
public sealed class StatusBanner : Border
{
    public static readonly BindableProperty TextProperty = BindableProperty.Create(
        nameof(Text), typeof(string), typeof(StatusBanner), propertyChanged: (b, _, _) => ((StatusBanner)b).Update());

    public static readonly BindableProperty KindProperty = BindableProperty.Create(
        nameof(Kind), typeof(BannerKind), typeof(StatusBanner), BannerKind.Error, propertyChanged: (b, _, _) => ((StatusBanner)b).Update());

    private readonly Label _icon = new() { FontFamily = Icons.FontFamily, FontSize = 20, VerticalOptions = LayoutOptions.Start };
    private readonly Label _text = new() { FontSize = 14, VerticalOptions = LayoutOptions.Center };

    public StatusBanner()
    {
        StrokeShape = new Microsoft.Maui.Controls.Shapes.RoundRectangle { CornerRadius = 12 };
        StrokeThickness = 1;
        Padding = new Thickness(12, 10);
        Content = new Grid
        {
            ColumnDefinitions = [new ColumnDefinition(GridLength.Auto), new ColumnDefinition(GridLength.Star)],
            ColumnSpacing = 10,
            Children = { _icon, _text },
        };
        Grid.SetColumn(_text, 1);
        Update();
    }

    public string? Text
    {
        get => (string?)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public BannerKind Kind
    {
        get => (BannerKind)GetValue(KindProperty);
        set => SetValue(KindProperty, value);
    }

    private void Update()
    {
        // Klucze palety (DarkTheme/LightTheme.xaml) — kolory zmieniają się razem z motywem.
        var (icon, prefix) = Kind switch
        {
            BannerKind.Success => (Icons.CheckCircle, "Ok"),
            BannerKind.Warning => (Icons.Warning, "Warn"),
            BannerKind.Info => (Icons.Info, "Info"),
            _ => (Icons.Error, "Danger"),
        };
        _icon.Text = icon;
        _icon.SetDynamicResource(Label.TextColorProperty, prefix + "Text");
        _text.SetDynamicResource(Label.TextColorProperty, prefix + "Text");
        SetDynamicResource(BackgroundColorProperty, prefix + "Soft");
        SetDynamicResource(StrokeProperty, prefix + "Stroke");
        _text.Text = Text;
        IsVisible = !string.IsNullOrWhiteSpace(Text);
    }
}
