using System.Globalization;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;

namespace Guardian.APP.Core.Api;

/// <summary>
/// Endpointy dla zalogowanego użytkownika. <see cref="HttpClient"/> musi mieć w potoku <see cref="AuthTokenHandler"/>.
/// Kolejne kroki etapu 4 dokładają tu metody (szczegóły zdarzenia, wideo, „Moja twarz”, push).
/// </summary>
public sealed class GuardianApi(HttpClient http, IServerSettings settings)
{
    public Task<MeResponse> GetMeAsync(CancellationToken ct = default) => GetAsync<MeResponse>("/me", ct);

    public Task<FamilyDto> JoinFamilyAsync(string code, CancellationToken ct = default) =>
        SendAsync<FamilyDto>(HttpMethod.Post, "/families/join", new JoinFamilyRequest { Code = code.Trim().ToUpperInvariant() }, ct);

    public Task<UnreadCountDto> GetUnreadCountAsync(CancellationToken ct = default) =>
        GetAsync<UnreadCountDto>("/incidents/unread-count", ct);

    public Task<IncidentPageDto> GetIncidentsAsync(Guid? familyId = null, IncidentStatus? status = null, bool unreadOnly = false,
        Guid? before = null, int limit = 20, CancellationToken ct = default)
    {
        var query = new List<string> { $"limit={limit.ToString(CultureInfo.InvariantCulture)}" };
        if (familyId is not null) query.Add($"familyId={familyId}");
        if (status is not null) query.Add($"status={status}");
        if (unreadOnly) query.Add("unreadOnly=true");
        if (before is not null) query.Add($"before={before}");
        return GetAsync<IncidentPageDto>($"/incidents?{string.Join('&', query)}", ct);
    }

    private Task<T> GetAsync<T>(string path, CancellationToken ct) => SendAsync<T>(HttpMethod.Get, path, null, ct);

    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, CancellationToken ct)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(method, ApiHttp.BuildUri(settings, path), body), ct);
        return await ApiHttp.ReadAsync<T>(response, ct);
    }
}
