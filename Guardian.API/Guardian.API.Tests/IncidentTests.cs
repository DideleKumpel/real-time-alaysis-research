using System.Buffers.Text;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Tests.Infrastructure;

namespace Guardian.API.Tests;

public sealed class IncidentTests(ApiFactory factory) : ApiTestBase(factory)
{
    private sealed record Setup(TestUser Owner, Guid FamilyId, TestDevice Device);

    private async Task<Setup> SetupAsync()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);
        await (await device.Client.PutJsonAsync("/api/v1/devices/me/cameras",
            new { cameras = new[] { new { localId = "cam-1", name = "Wejście" } } })).ShouldBe(HttpStatusCode.OK);
        return new Setup(owner, familyId, device);
    }

    private static object IncidentBody(Guid id, string? cameraLocalId = "cam-1", IEnumerable<Guid>? recognized = null) => new
    {
        id,
        cameraLocalId,
        reason = "UnknownFace",
        startedAt = DateTime.UtcNow.AddSeconds(-20),
        endedAt = DateTime.UtcNow.AddSeconds(-8),
        personsCount = 1,
        recognizedIdentityIds = recognized ?? [],
    };

    private static async Task<Guid> CreateIncidentAsync(TestDevice device)
    {
        var id = Guid.CreateVersion7();
        await (await device.Client.PostJsonAsync("/api/v1/devices/me/incidents", IncidentBody(id))).ShouldBe(HttpStatusCode.Created);
        return id;
    }

    private static Task<HttpResponseMessage> PutFileAsync(TestDevice device, Guid incidentId, string kind, byte[] bytes, string contentType)
    {
        var content = new ByteArrayContent(bytes);
        content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        return device.Client.PutAsync($"/api/v1/devices/me/incidents/{incidentId}/{kind}", content);
    }

    [Fact]
    public async Task Create_IsIdempotent()
    {
        var s = await SetupAsync();
        var id = Guid.CreateVersion7();

        var first = await (await s.Device.Client.PostJsonAsync("/api/v1/devices/me/incidents", IncidentBody(id))).ReadAsync<IncidentDto>(HttpStatusCode.Created);
        var retry = await s.Device.Client.PostJsonAsync("/api/v1/devices/me/incidents", IncidentBody(id));

        await retry.ShouldBe(HttpStatusCode.OK);
        Assert.NotNull(first.CameraId);
        var page = await s.Owner.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents");
        Assert.Single(page.Items);
    }

    [Fact]
    public async Task Create_SameIdFromOtherDevice_Returns409()
    {
        var s = await SetupAsync();
        var otherDevice = await PairDeviceAsync(s.Owner, s.FamilyId, "Laptop");
        var id = await CreateIncidentAsync(s.Device);

        var response = await otherDevice.Client.PostJsonAsync("/api/v1/devices/me/incidents", IncidentBody(id));

        await response.ShouldFail(HttpStatusCode.Conflict, "id_conflict");
    }

    [Fact]
    public async Task Create_UnknownCameraAndForeignIdentities_AreIgnored()
    {
        var s = await SetupAsync();
        var own = await (await s.Owner.Client.PostJsonAsync($"/api/v1/families/{s.FamilyId}/face-identities", new { displayName = "Babcia" }))
            .ReadAsync<FaceIdentityDto>(HttpStatusCode.Created);
        var id = Guid.CreateVersion7();

        var created = await (await s.Device.Client.PostJsonAsync("/api/v1/devices/me/incidents",
            IncidentBody(id, "cam-unknown", [own.Id, Guid.NewGuid()]))).ReadAsync<IncidentDto>(HttpStatusCode.Created);

        Assert.Null(created.CameraId);
        Assert.Equal([own.Id], created.RecognizedIdentityIds);
        var details = await s.Owner.Client.GetJsonAsync<IncidentDetailsDto>($"/api/v1/incidents/{id}");
        Assert.Equal("Babcia", Assert.Single(details.RecognizedIdentities).DisplayName);
    }

    [Fact]
    public async Task Create_InvalidTimes_Returns400()
    {
        var s = await SetupAsync();

        var response = await s.Device.Client.PostJsonAsync("/api/v1/devices/me/incidents", new
        {
            id = Guid.CreateVersion7(), reason = "NoFace", startedAt = DateTime.UtcNow, endedAt = DateTime.UtcNow.AddMinutes(-1), personsCount = 1,
        });

        await response.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
    }

    [Fact]
    public async Task VideoUpload_SignedUrl_SupportsRange()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);
        var video = Enumerable.Range(0, 4096).Select(i => (byte)i).ToArray();

        await (await s.Owner.Client.GetAsync($"/api/v1/incidents/{id}/video-url")).ShouldFail(HttpStatusCode.NotFound, "not_found");
        await (await PutFileAsync(s.Device, id, "video", video, "video/mp4")).ShouldBe(HttpStatusCode.NoContent);
        await (await PutFileAsync(s.Device, id, "thumbnail", [0xFF, 0xD8, 0xFF, 0xD9], "image/jpeg")).ShouldBe(HttpStatusCode.NoContent);

        var url = await s.Owner.Client.GetJsonAsync<FileUrlDto>($"/api/v1/incidents/{id}/video-url");
        var full = await Anonymous().GetAsync(url.Url);
        Assert.Equal(video, await full.Content.ReadAsByteArrayAsync());
        Assert.Contains("private", full.Headers.CacheControl!.ToString());

        var request = new HttpRequestMessage(HttpMethod.Get, url.Url);
        request.Headers.Range = new RangeHeaderValue(10, 19);
        var partial = await Anonymous().SendAsync(request);
        await partial.ShouldBe(HttpStatusCode.PartialContent);
        Assert.Equal(video[10..20], await partial.Content.ReadAsByteArrayAsync());

        var item = Assert.Single((await s.Owner.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents")).Items);
        Assert.True(item.HasVideo);
        Assert.NotNull(item.ThumbnailUrl);
    }

    [Fact]
    public async Task VideoUpload_RetryOverwritesPreviousAttempt()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);

        await (await PutFileAsync(s.Device, id, "video", [1, 2, 3], "video/mp4")).ShouldBe(HttpStatusCode.NoContent);
        await (await PutFileAsync(s.Device, id, "video", [4, 5, 6, 7], "video/mp4")).ShouldBe(HttpStatusCode.NoContent);

        var url = await s.Owner.Client.GetJsonAsync<FileUrlDto>($"/api/v1/incidents/{id}/video-url");
        Assert.Equal([4, 5, 6, 7], await (await Anonymous().GetAsync(url.Url)).Content.ReadAsByteArrayAsync());
    }

    [Fact]
    public async Task VideoUpload_TooLargeOrWrongType_Rejected()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);

        var tooLarge = await PutFileAsync(s.Device, id, "video", new byte[ApiFactory.MaxVideoBytes + 1], "video/mp4");
        var wrongType = await PutFileAsync(s.Device, id, "video", [1, 2, 3], "video/avi");

        await tooLarge.ShouldFail(HttpStatusCode.RequestEntityTooLarge, "file_too_large");
        await wrongType.ShouldFail(HttpStatusCode.UnsupportedMediaType, "unsupported_media_type");
    }

    [Fact]
    public async Task SignedUrl_TamperedOrExpired_Returns404()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);
        await (await PutFileAsync(s.Device, id, "video", [1, 2, 3], "video/mp4")).ShouldBe(HttpStatusCode.NoContent);
        var url = await s.Owner.Client.GetJsonAsync<FileUrlDto>($"/api/v1/incidents/{id}/video-url");
        var fileId = Guid.Parse(new Uri(url.Url).Segments[^1]);

        var tampered = await Anonymous().GetAsync(url.Url.Replace("sig=", "sig=x"));
        // Poprawnie podpisany, ale wygasły link.
        var exp = DateTimeOffset.UtcNow.AddMinutes(-1).ToUnixTimeSeconds();
        var sig = Base64Url.EncodeToString(HMACSHA256.HashData(Encoding.UTF8.GetBytes(ApiFactory.StorageSigningKey),
            Encoding.UTF8.GetBytes($"{fileId}:{exp}")));
        var expired = await Anonymous().GetAsync($"/api/v1/files/{fileId}?exp={exp}&sig={sig}");

        await tampered.ShouldFail(HttpStatusCode.NotFound, "not_found");
        await expired.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task OtherFamilyMember_Gets404_MemberCannotDelete()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);
        var member = await AddMemberAsync(s.Owner, s.FamilyId);
        var stranger = await RegisterAsync();
        await CreateFamilyAsync(stranger);

        await (await stranger.Client.GetAsync($"/api/v1/incidents/{id}")).ShouldFail(HttpStatusCode.NotFound, "not_found");
        Assert.Empty((await stranger.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents")).Items);
        await (await member.Client.GetAsync($"/api/v1/incidents/{id}")).ShouldBe(HttpStatusCode.OK);
        await (await member.Client.DeleteAsync($"/api/v1/incidents/{id}")).ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
        await (await s.Owner.Client.DeleteAsync($"/api/v1/incidents/{id}")).ShouldBe(HttpStatusCode.NoContent);
        await (await s.Owner.Client.GetAsync($"/api/v1/incidents/{id}")).ShouldBe(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task UpdateStatus_SetsReviewer()
    {
        var s = await SetupAsync();
        var id = await CreateIncidentAsync(s.Device);

        var reviewed = await (await s.Owner.Client.PatchJsonAsync($"/api/v1/incidents/{id}/status", new { status = "FalseAlarm", note = "Kurier" }))
            .ReadAsync<IncidentDetailsDto>();

        Assert.Equal(IncidentStatus.FalseAlarm, reviewed.Status);
        Assert.Equal(s.Owner.Id, reviewed.ReviewedBy!.Id);
        Assert.Equal("Kurier", reviewed.Note);
        var filtered = await s.Owner.Client.GetJsonAsync<IncidentPageDto>($"/api/v1/incidents?familyId={s.FamilyId}&status=New");
        Assert.Empty(filtered.Items);
    }

    [Fact]
    public async Task List_PaginatesWithoutDuplicates()
    {
        var s = await SetupAsync();
        var created = new List<Guid>();
        for (var i = 0; i < 5; i++)
            created.Add(await CreateIncidentAsync(s.Device));

        var seen = new List<Guid>();
        Guid? cursor = null;
        var pages = 0;
        do
        {
            var page = await s.Owner.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents?limit=2" + (cursor is null ? "" : $"&before={cursor}"));
            seen.AddRange(page.Items.Select(x => x.Id));
            cursor = page.NextCursor;
            pages++;
        } while (cursor is not null);

        Assert.Equal(3, pages);
        Assert.Equal(created.Order(), seen.Order());
        Assert.Equal(seen.Count, seen.Distinct().Count());
    }
}
