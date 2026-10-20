using System.Globalization;
using System.Net.Http.Headers;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;

namespace Guardian.APP.Core.Api;

/// <summary>Endpointy dla zalogowanego użytkownika. <see cref="HttpClient"/> musi mieć w potoku <see cref="AuthTokenHandler"/>.</summary>
public sealed class GuardianApi(HttpClient http, IServerSettings settings)
{
    // --- konto ---------------------------------------------------------------------------

    public Task<MeResponse> GetMeAsync(CancellationToken ct = default) => GetAsync<MeResponse>("/me", ct);

    public Task<UserDto> UpdateMeAsync(string firstName, string lastName, CancellationToken ct = default) =>
        SendAsync<UserDto>(HttpMethod.Patch, "/me", new UpdateMeRequest { FirstName = firstName.Trim(), LastName = lastName.Trim() }, ct);

    public Task ChangePasswordAsync(string currentPassword, string newPassword, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Post, "/me/password", new ChangePasswordRequest { CurrentPassword = currentPassword, NewPassword = newPassword }, ct);

    public Task DeleteAccountAsync(string password, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Delete, "/me", new DeleteAccountRequest { Password = password }, ct);

    // --- rodziny -----------------------------------------------------------------------------

    public Task<List<FamilyDto>> GetFamiliesAsync(CancellationToken ct = default) => GetAsync<List<FamilyDto>>("/families/mine", ct);

    public Task<FamilyDto> JoinFamilyAsync(string code, CancellationToken ct = default) =>
        SendAsync<FamilyDto>(HttpMethod.Post, "/families/join", new JoinFamilyRequest { Code = code.Trim().ToUpperInvariant() }, ct);

    public Task<List<MemberDto>> GetMembersAsync(Guid familyId, CancellationToken ct = default) =>
        GetAsync<List<MemberDto>>($"/families/{familyId}/members", ct);

    public Task<MemberDto> SetNotificationsAsync(Guid familyId, bool enabled, CancellationToken ct = default) =>
        SendAsync<MemberDto>(HttpMethod.Patch, $"/families/{familyId}/members/me", new UpdateMyMembershipRequest { NotificationsEnabled = enabled }, ct);

    public Task LeaveFamilyAsync(Guid familyId, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Delete, $"/families/{familyId}/members/me", null, ct);

    // --- zdarzenia -----------------------------------------------------------------------------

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

    public Task<IncidentDetailsDto> GetIncidentAsync(Guid id, CancellationToken ct = default) =>
        GetAsync<IncidentDetailsDto>($"/incidents/{id}", ct);

    /// <summary>Podpisany URL nagrania (ważny ok. 15 min, obsługuje przewijanie).</summary>
    public Task<FileUrlDto> GetVideoUrlAsync(Guid id, CancellationToken ct = default) =>
        GetAsync<FileUrlDto>($"/incidents/{id}/video-url", ct);

    public Task MarkReadAsync(Guid id, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Post, $"/incidents/{id}/read", null, ct);

    public Task<MarkAllReadResponse> MarkAllReadAsync(Guid? familyId = null, CancellationToken ct = default) =>
        SendAsync<MarkAllReadResponse>(HttpMethod.Post, "/incidents/read-all" + (familyId is null ? "" : $"?familyId={familyId}"), null, ct);

    public Task<IncidentDetailsDto> SetIncidentStatusAsync(Guid id, IncidentStatus status, string? note, CancellationToken ct = default) =>
        SendAsync<IncidentDetailsDto>(HttpMethod.Patch, $"/incidents/{id}/status", new UpdateIncidentStatusRequest { Status = status, Note = note }, ct);

    public Task DeleteIncidentAsync(Guid id, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Delete, $"/incidents/{id}", null, ct);

    // --- moja twarz ----------------------------------------------------------------------------

    public Task<MyFaceDto> GetMyFaceAsync(CancellationToken ct = default) => GetAsync<MyFaceDto>("/me/face", ct);

    public Task<MyFaceDto> ConsentAsync(CancellationToken ct = default) => SendAsync<MyFaceDto>(HttpMethod.Post, "/me/face/consent", null, ct);

    public Task<List<MyFaceSampleDto>> GetMySamplesAsync(CancellationToken ct = default) =>
        GetAsync<List<MyFaceSampleDto>>("/me/face/samples", ct);

    /// <summary>Zdjęcie JPEG (już przeskalowane, bez EXIF). Własny <paramref name="id"/> — ponowienie bez duplikatu.</summary>
    public async Task<MyFaceSampleDto> UploadMySampleAsync(byte[] jpeg, Guid id, CancellationToken ct = default)
    {
        var image = new ByteArrayContent(jpeg);
        image.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
        var form = new MultipartFormDataContent
        {
            { image, "file", "face.jpg" },
            { new StringContent(id.ToString()), "id" },
        };
        using var request = new HttpRequestMessage(HttpMethod.Post, ApiHttp.BuildUri(settings, "/me/face/samples")) { Content = form };
        using var response = await ApiHttp.SendAsync(http, request, ct);
        return await ApiHttp.ReadAsync<MyFaceSampleDto>(response, ct);
    }

    public Task DeleteMySampleAsync(Guid id, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Delete, $"/me/face/samples/{id}", null, ct);

    public Task DeleteMyFaceAsync(CancellationToken ct = default) => SendAsync(HttpMethod.Delete, "/me/face", null, ct);

    // --- powiadomienia -------------------------------------------------------------------------

    public Task RegisterPushTokenAsync(string token, string? deviceLabel, string? appVersion, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Post, "/me/push-tokens", new RegisterPushTokenRequest
        {
            Token = token, Platform = PushPlatform.Android, DeviceLabel = deviceLabel, AppVersion = appVersion,
        }, ct);

    public Task UnregisterPushTokenAsync(string token, CancellationToken ct = default) =>
        SendAsync(HttpMethod.Delete, $"/me/push-tokens/{Uri.EscapeDataString(token)}", null, ct);

    // --- pomocnicze ------------------------------------------------------------------------------

    private Task<T> GetAsync<T>(string path, CancellationToken ct) => SendAsync<T>(HttpMethod.Get, path, null, ct);

    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, CancellationToken ct)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(method, ApiHttp.BuildUri(settings, path), body), ct);
        return await ApiHttp.ReadAsync<T>(response, ct);
    }

    private async Task SendAsync(HttpMethod method, string path, object? body, CancellationToken ct)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(method, ApiHttp.BuildUri(settings, path), body), ct);
    }
}
