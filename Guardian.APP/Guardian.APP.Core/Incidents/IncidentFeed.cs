using System.Globalization;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Incidents;

public enum IncidentFilter
{
    All,
    Unread,
    New,
    Confirmed,
    FalseAlarm,
}

/// <summary>Lista zdarzeń stronicowana kursorem (<c>before = nextCursor</c>) z filtrem i wyborem rodziny.</summary>
public sealed class IncidentFeed(GuardianApi api)
{
    public const int PageSize = 20;

    private readonly HashSet<Guid> _seen = [];
    private Guid? _cursor;

    /// <summary>Null = wszystkie rodziny użytkownika.</summary>
    public Guid? FamilyId { get; set; }
    public IncidentFilter Filter { get; set; } = IncidentFilter.All;
    public bool HasMore { get; private set; } = true;
    public bool IsLoading { get; private set; }

    public static readonly IReadOnlyDictionary<IncidentFilter, string> FilterLabels = new Dictionary<IncidentFilter, string>
    {
        [IncidentFilter.All] = "Wszystkie",
        [IncidentFilter.Unread] = "Nieprzeczytane",
        [IncidentFilter.New] = "Nowe",
        [IncidentFilter.Confirmed] = "Potwierdzone",
        [IncidentFilter.FalseAlarm] = "Fałszywe alarmy",
    };

    /// <summary>Pierwsza strona (po zmianie filtra, rodziny albo przy odświeżeniu).</summary>
    public Task<IReadOnlyList<IncidentListItemDto>> LoadFirstAsync(CancellationToken ct = default)
    {
        _seen.Clear();
        _cursor = null;
        HasMore = true;
        return LoadNextAsync(ct);
    }

    /// <summary>Kolejna strona; zwraca tylko nowe elementy (bez duplikatów). Pusta lista, gdy to już koniec.</summary>
    public async Task<IReadOnlyList<IncidentListItemDto>> LoadNextAsync(CancellationToken ct = default)
    {
        if (!HasMore || IsLoading)
            return [];
        IsLoading = true;
        try
        {
            var (status, unreadOnly) = Filter switch
            {
                IncidentFilter.Unread => ((IncidentStatus?)null, true),
                IncidentFilter.New => (IncidentStatus.New, false),
                IncidentFilter.Confirmed => (IncidentStatus.Confirmed, false),
                IncidentFilter.FalseAlarm => (IncidentStatus.FalseAlarm, false),
                _ => ((IncidentStatus?)null, false),
            };
            var page = await api.GetIncidentsAsync(FamilyId, status, unreadOnly, _cursor, PageSize, ct);
            _cursor = page.NextCursor;
            HasMore = page.NextCursor is not null;
            return page.Items.Where(i => _seen.Add(i.Id)).ToList();
        }
        finally
        {
            IsLoading = false;
        }
    }

    /// <summary>Nagłówek grupy dni na liście: „Dzisiaj”, „Wczoraj” albo data.</summary>
    public static string DayTitle(DateTime localTime, DateTime today) =>
        (today.Date - localTime.Date).Days switch
        {
            0 => "Dzisiaj",
            1 => "Wczoraj",
            _ => localTime.ToString("dddd, d MMMM yyyy", CultureInfo.GetCultureInfo("pl-PL")),
        };
}
