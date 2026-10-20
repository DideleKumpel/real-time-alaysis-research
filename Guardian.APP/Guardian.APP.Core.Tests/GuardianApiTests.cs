using System.Net;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Incidents;

namespace Guardian.APP.Core.Tests;

public sealed class GuardianApiTests
{
    private static (GuardianApi Api, StubHandler Server) Create(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond)
    {
        var server = new StubHandler(respond);
        return (new GuardianApi(new HttpClient(server), new FixedServerSettings()), server);
    }

    private static IncidentListItemDto Item(Guid id) =>
        new(id, Guid.Empty, "Salon", "Wejście", IncidentReason.UnknownFace, IncidentStatus.New, DateTime.UtcNow, 10, 1, true, null, false);

    [Fact]
    public async Task Feed_PagesWithCursorUntilEnd_WithoutDuplicates()
    {
        var ids = Enumerable.Range(0, 5).Select(_ => Guid.NewGuid()).ToList();
        var (api, server) = Create(request =>
        {
            var query = request.RequestUri!.Query;
            var page = query.Contains("before=") ? new IncidentPageDto([Item(ids[3]), Item(ids[4])], null)
                                                 : new IncidentPageDto([Item(ids[0]), Item(ids[1]), Item(ids[3])], ids[3]);
            return Task.FromResult(Responses.Json(page));
        });
        var feed = new IncidentFeed(api);

        var first = await feed.LoadFirstAsync();
        var second = await feed.LoadNextAsync();
        var third = await feed.LoadNextAsync();

        Assert.Equal(3, first.Count);
        Assert.Equal([ids[4]], second.Select(i => i.Id)); // ids[3] już był — bez duplikatu
        Assert.Empty(third);
        Assert.False(feed.HasMore);
        Assert.Equal(2, server.Requests.Count);
        Assert.Contains($"before={ids[3]}", server.Requests[1].RequestUri!.Query);
    }

    [Theory]
    [InlineData(IncidentFilter.Unread, "unreadOnly=true")]
    [InlineData(IncidentFilter.FalseAlarm, "status=FalseAlarm")]
    [InlineData(IncidentFilter.New, "status=New")]
    public async Task Feed_FilterAndFamilyInQuery(IncidentFilter filter, string expected)
    {
        var (api, server) = Create(_ => Task.FromResult(Responses.Json(new IncidentPageDto([], null))));
        var familyId = Guid.NewGuid();
        var feed = new IncidentFeed(api) { Filter = filter, FamilyId = familyId };

        await feed.LoadFirstAsync();

        var query = server.Requests.Single().RequestUri!.Query;
        Assert.Contains(expected, query);
        Assert.Contains($"familyId={familyId}", query);
    }

    [Fact]
    public void DayTitle_TodayYesterdayAndDate()
    {
        var today = new DateTime(2026, 10, 21, 9, 0, 0);

        Assert.Equal("Dzisiaj", IncidentFeed.DayTitle(today.AddHours(-1), today));
        Assert.Equal("Wczoraj", IncidentFeed.DayTitle(today.AddDays(-1), today));
        Assert.Equal("poniedziałek, 19 października 2026", IncidentFeed.DayTitle(today.AddDays(-2), today));
    }

    [Fact]
    public async Task UploadMySample_SendsMultipartWithImageAndId()
    {
        string? body = null;
        var (api, _) = Create(async request =>
        {
            body = await request.Content!.ReadAsStringAsync();
            return Responses.Json(new MyFaceSampleDto(Guid.NewGuid(), FaceSampleStatus.Pending, null, DateTime.UtcNow, null, "http://x"),
                HttpStatusCode.Created);
        });
        var id = Guid.NewGuid();

        var sample = await api.UploadMySampleAsync([0xFF, 0xD8, 0xFF, 0xD9], id);

        Assert.Equal(FaceSampleStatus.Pending, sample.Status);
        Assert.Contains("name=file; filename=face.jpg", body);
        Assert.Contains("Content-Type: image/jpeg", body);
        Assert.Contains(id.ToString(), body);
    }

    [Fact]
    public async Task DeleteAccount_SendsPasswordInBody()
    {
        HttpRequestMessage? seen = null;
        string? body = null;
        var (api, _) = Create(async request =>
        {
            seen = request;
            body = await request.Content!.ReadAsStringAsync();
            return new HttpResponseMessage(HttpStatusCode.NoContent);
        });

        await api.DeleteAccountAsync("Password123!");

        Assert.Equal((HttpMethod.Delete, "/api/v1/me"), (seen!.Method, seen.RequestUri!.AbsolutePath));
        Assert.Contains("\"password\":\"Password123!\"", body);
    }

    [Fact]
    public async Task UnregisterPushToken_EscapesTokenInPath()
    {
        HttpRequestMessage? seen = null;
        var (api, _) = Create(request =>
        {
            seen = request;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NoContent));
        });

        await api.UnregisterPushTokenAsync("abc:def/ghi");

        Assert.EndsWith("/me/push-tokens/abc%3Adef%2Fghi", seen!.RequestUri!.AbsoluteUri);
    }
}
