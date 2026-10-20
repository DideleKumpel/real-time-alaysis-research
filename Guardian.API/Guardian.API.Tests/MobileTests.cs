using System.Diagnostics;
using System.Net;
using Guardian.API.Models.Dtos;
using Guardian.API.Tests.Infrastructure;
using Microsoft.AspNetCore.Hosting;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Tests;

/// <summary>Etap 3: odczyty incydentów, powiadomienia push, usunięcie konta, limit prób logowania.</summary>
public sealed class MobileTests(ApiFactory factory) : ApiTestBase(factory)
{
    private sealed record Setup(TestUser Owner, Guid FamilyId, TestDevice Device);

    private async Task<Setup> SetupAsync(string familyName = "Dom")
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner, familyName);
        var device = await PairDeviceAsync(owner, familyId, "Komputer salon");
        await (await device.Client.PutJsonAsync("/api/v1/devices/me/cameras",
            new { cameras = new[] { new { localId = "cam-1", name = "Wejście" } } })).ShouldBe(HttpStatusCode.OK);
        return new Setup(owner, familyId, device);
    }

    private static async Task<Guid> CreateIncidentAsync(TestDevice device)
    {
        var id = Guid.CreateVersion7();
        await (await device.Client.PostJsonAsync("/api/v1/devices/me/incidents", new
        {
            id, cameraLocalId = "cam-1", reason = "UnknownFace", startedAt = DateTime.UtcNow.AddSeconds(-20),
            endedAt = DateTime.UtcNow.AddSeconds(-8), personsCount = 1,
        })).ShouldBe(HttpStatusCode.Created);
        return id;
    }

    private static Task<HttpResponseMessage> RegisterTokenAsync(TestUser user, string token) =>
        user.Client.PostJsonAsync("/api/v1/me/push-tokens", new { token, platform = "Android", deviceLabel = "Pixel", appVersion = "1.0" });

    // --- odczyty -------------------------------------------------------------------------

    [Fact]
    public async Task Read_UpdatesUnreadCountListAndDetails()
    {
        var s = await SetupAsync();
        var first = await CreateIncidentAsync(s.Device);
        await CreateIncidentAsync(s.Device);

        Assert.Equal(2, (await s.Owner.Client.GetJsonAsync<UnreadCountDto>("/api/v1/incidents/unread-count")).Total);
        await (await s.Owner.Client.PostAsync($"/api/v1/incidents/{first}/read", null)).ShouldBe(HttpStatusCode.NoContent);
        await (await s.Owner.Client.PostAsync($"/api/v1/incidents/{first}/read", null)).ShouldBe(HttpStatusCode.NoContent);

        var count = await s.Owner.Client.GetJsonAsync<UnreadCountDto>("/api/v1/incidents/unread-count");
        Assert.Equal(1, count.Total);
        Assert.Equal((s.FamilyId, 1), (Assert.Single(count.Families).FamilyId, count.Families[0].Count));
        var unread = await s.Owner.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents?unreadOnly=true");
        Assert.DoesNotContain(unread.Items, i => i.Id == first);
        var all = await s.Owner.Client.GetJsonAsync<IncidentPageDto>("/api/v1/incidents");
        Assert.True(all.Items.Single(i => i.Id == first).IsRead);
        var details = await s.Owner.Client.GetJsonAsync<IncidentDetailsDto>($"/api/v1/incidents/{first}");
        Assert.True(details.IsRead);
        Assert.Equal(s.Owner.Id, Assert.Single(details.ReadBy).UserId);
    }

    [Fact]
    public async Task Read_ForeignIncident_Returns404()
    {
        var s = await SetupAsync();
        var incident = await CreateIncidentAsync(s.Device);
        var stranger = await RegisterAsync();

        await (await stranger.Client.PostAsync($"/api/v1/incidents/{incident}/read", null)).ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task ReadAll_ForOneFamily_LeavesOtherFamily()
    {
        var a = await SetupAsync("Dom");
        var b = await SetupAsync("Działka");
        var code = (await (await b.Owner.Client.PostJsonAsync($"/api/v1/families/{b.FamilyId}/invitations", new { role = "Member" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created)).Code;
        await (await a.Owner.Client.PostJsonAsync("/api/v1/families/join", new { code })).ShouldBe(HttpStatusCode.OK);
        await CreateIncidentAsync(a.Device);
        await CreateIncidentAsync(a.Device);
        await CreateIncidentAsync(b.Device);

        var marked = await (await a.Owner.Client.PostAsync($"/api/v1/incidents/read-all?familyId={a.FamilyId}", null))
            .ReadAsync<MarkAllReadResponse>();

        Assert.Equal(2, marked.Marked);
        var count = await a.Owner.Client.GetJsonAsync<UnreadCountDto>("/api/v1/incidents/unread-count");
        Assert.Equal((1, b.FamilyId), (count.Total, Assert.Single(count.Families).FamilyId));
    }

    [Fact]
    public async Task IncidentsBeforeJoining_AreNotUnread()
    {
        var s = await SetupAsync();
        await CreateIncidentAsync(s.Device);
        var member = await AddMemberAsync(s.Owner, s.FamilyId);

        Assert.Equal(0, (await member.Client.GetJsonAsync<UnreadCountDto>("/api/v1/incidents/unread-count")).Total);
        await CreateIncidentAsync(s.Device);
        Assert.Equal(1, (await member.Client.GetJsonAsync<UnreadCountDto>("/api/v1/incidents/unread-count")).Total);
    }

    // --- powiadomienia ------------------------------------------------------------------------

    [Fact]
    public async Task Incident_PushedOnlyToMembersWithNotificationsEnabled()
    {
        var s = await SetupAsync();
        var muted = await AddMemberAsync(s.Owner, s.FamilyId);
        var stranger = (await SetupAsync("Inna")).Owner;
        await (await RegisterTokenAsync(s.Owner, "owner-phone")).ShouldBe(HttpStatusCode.NoContent);
        await (await RegisterTokenAsync(muted, "muted-phone")).ShouldBe(HttpStatusCode.NoContent);
        await (await RegisterTokenAsync(stranger, "stranger-phone")).ShouldBe(HttpStatusCode.NoContent);
        await (await muted.Client.PatchJsonAsync($"/api/v1/families/{s.FamilyId}/members/me", new { notificationsEnabled = false }))
            .ShouldBe(HttpStatusCode.OK);

        var incident = await CreateIncidentAsync(s.Device);

        var push = await Factory.Push.WaitForAsync(p => p.Message.Data.GetValueOrDefault("incidentId") == incident.ToString());
        Assert.Equal(["owner-phone"], push.Tokens);
        Assert.Equal("Obca osoba — Wejście", push.Message.Title);
        Assert.StartsWith("Komputer salon · ", push.Message.Body);
        Assert.Equal(s.FamilyId.ToString(), push.Message.Data["familyId"]);
    }

    [Fact]
    public async Task InvalidToken_IsRemovedAfterSend()
    {
        var s = await SetupAsync();
        await (await RegisterTokenAsync(s.Owner, "dead-phone")).ShouldBe(HttpStatusCode.NoContent);
        Factory.Push.InvalidTokens.Add("dead-phone");

        await CreateIncidentAsync(s.Device);
        await Factory.Push.WaitForAsync(p => p.Tokens.Contains("dead-phone"));

        var deadline = DateTime.UtcNow.AddSeconds(5);
        while (await WithDbAsync(db => db.PushTokens.AnyAsync()) && DateTime.UtcNow < deadline)
            await Task.Delay(50);
        Assert.False(await WithDbAsync(db => db.PushTokens.AnyAsync()));
    }

    [Fact]
    public async Task PushToken_MovesToNewAccount_AndUnregisterIsOwnerOnly()
    {
        var first = await RegisterAsync();
        var second = await RegisterAsync();
        await (await RegisterTokenAsync(first, "shared-phone")).ShouldBe(HttpStatusCode.NoContent);
        await (await RegisterTokenAsync(second, "shared-phone")).ShouldBe(HttpStatusCode.NoContent);

        Assert.Equal(second.Id, await WithDbAsync(db => db.PushTokens.Select(t => t.UserId).SingleAsync()));
        await (await first.Client.DeleteAsync("/api/v1/me/push-tokens/shared-phone")).ShouldBe(HttpStatusCode.NoContent);
        Assert.True(await WithDbAsync(db => db.PushTokens.AnyAsync()));
        await (await second.Client.DeleteAsync("/api/v1/me/push-tokens/shared-phone")).ShouldBe(HttpStatusCode.NoContent);
        Assert.False(await WithDbAsync(db => db.PushTokens.AnyAsync()));
    }

    [Fact]
    public async Task IncidentUpload_DoesNotWaitForPush()
    {
        var s = await SetupAsync();
        await (await RegisterTokenAsync(s.Owner, "slow-phone")).ShouldBe(HttpStatusCode.NoContent);
        Factory.Push.Delay = TimeSpan.FromSeconds(3);

        var watch = Stopwatch.StartNew();
        await CreateIncidentAsync(s.Device);
        watch.Stop();

        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(1.5), $"POST incydentu trwał {watch.Elapsed}");
        await Factory.Push.WaitForAsync(p => p.Tokens.Contains("slow-phone"));
    }

    // --- usunięcie konta ----------------------------------------------------------------------

    [Fact]
    public async Task DeleteAccount_WrongPassword_Returns400()
    {
        var user = await RegisterAsync();

        var response = await user.Client.SendAsync(new HttpRequestMessage(HttpMethod.Delete, "/api/v1/me")
        {
            Content = JsonContent(new { password = "WrongPass1!" }),
        });

        await response.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
    }

    [Fact]
    public async Task DeleteAccount_LastOwnerWithMembers_Returns409()
    {
        var s = await SetupAsync();
        await AddMemberAsync(s.Owner, s.FamilyId);

        var response = await DeleteAccountAsync(s.Owner);

        await response.ShouldFail(HttpStatusCode.Conflict, "owner_must_transfer");
        Assert.True(await WithDbAsync(db => db.Users.AnyAsync(u => u.Id == s.Owner.Id)));
    }

    [Fact]
    public async Task DeleteAccount_SoleMember_RemovesFamilyFilesAndFace()
    {
        var s = await SetupAsync();
        var incident = await CreateIncidentAsync(s.Device);
        var video = new ByteArrayContent([1, 2, 3]);
        video.Headers.ContentType = new("video/mp4");
        await (await s.Device.Client.PutAsync($"/api/v1/devices/me/incidents/{incident}/video", video)).ShouldBe(HttpStatusCode.NoContent);
        await (await s.Owner.Client.PostAsync("/api/v1/me/face/consent", null)).ShouldBe(HttpStatusCode.OK);

        await (await DeleteAccountAsync(s.Owner)).ShouldBe(HttpStatusCode.NoContent);

        await (await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email = s.Owner.Email, password = Password }))
            .ShouldFail(HttpStatusCode.Unauthorized, "invalid_credentials");
        Assert.False(await WithDbAsync(db => db.Families.AnyAsync()));
        Assert.False(await WithDbAsync(db => db.FaceIdentities.AnyAsync()));
        Assert.False(await WithDbAsync(db => db.StoredFiles.AnyAsync()));
    }

    [Fact]
    public async Task DeleteAccount_Member_LeavesFamilyIntact()
    {
        var s = await SetupAsync();
        var member = await AddMemberAsync(s.Owner, s.FamilyId);

        await (await DeleteAccountAsync(member)).ShouldBe(HttpStatusCode.NoContent);

        var members = await s.Owner.Client.GetJsonAsync<List<MemberDto>>($"/api/v1/families/{s.FamilyId}/members");
        Assert.Equal(s.Owner.Id, Assert.Single(members).UserId);
    }

    private static Task<HttpResponseMessage> DeleteAccountAsync(TestUser user) =>
        user.Client.SendAsync(new HttpRequestMessage(HttpMethod.Delete, "/api/v1/me") { Content = JsonContent(new { password = Password }) });

    private static HttpContent JsonContent(object body) =>
        System.Net.Http.Json.JsonContent.Create(body, options: HttpExtensions.Json);

    // --- limit prób logowania -----------------------------------------------------------------

    [Fact]
    public async Task Login_RateLimitedPerIp()
    {
        using var limited = Factory.WithWebHostBuilder(b => b.UseSetting("RateLimit:AuthPermitLimit", "3"));
        var client = limited.CreateClient();

        for (var i = 0; i < 3; i++)
            await (await client.PostJsonAsync("/api/v1/auth/login", new { email = "x@example.com", password = "WrongPass1!" }))
                .ShouldBe(HttpStatusCode.Unauthorized);
        var blocked = await client.PostJsonAsync("/api/v1/auth/login", new { email = "x@example.com", password = "WrongPass1!" });

        await blocked.ShouldFail(HttpStatusCode.TooManyRequests, "too_many_requests");
        Assert.NotNull(blocked.Headers.RetryAfter);
    }
}
