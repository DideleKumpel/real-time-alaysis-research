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
        var (icon, fg, bg, stroke) = Kind switch
        {
            BannerKind.Success => (Icons.CheckCircle, "#A7F3D0", "#052E1A", "#14532D"),
            BannerKind.Warning => (Icons.Warning, "#FDE68A", "#3A2A05", "#713F12"),
            BannerKind.Info => (Icons.Info, "#BFDBFE", "#172554", "#1E3A8A"),
            _ => (Icons.Error, "#FCA5A5", "#3B0A0A", "#7F1D1D"),
        };
        _icon.Text = icon;
        _icon.TextColor = _text.TextColor = Color.FromArgb(fg);
        BackgroundColor = Color.FromArgb(bg);
        Stroke = Color.FromArgb(stroke);
        _text.Text = Text;
        IsVisible = !string.IsNullOrWhiteSpace(Text);
    }
}
