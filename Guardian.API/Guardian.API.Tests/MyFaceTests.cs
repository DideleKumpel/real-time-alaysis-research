using System.Net;
using System.Net.Http.Headers;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Tests.Infrastructure;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Tests;

/// <summary>„Moja twarz” w aplikacji mobilnej: zgoda, zdjęcia Pending przetwarzane przez stacje, usuwanie danych.</summary>
public sealed class MyFaceTests(ApiFactory factory) : ApiTestBase(factory)
{
    private static readonly byte[] Jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 0xFF, 0xD9];

    private static Task<HttpResponseMessage> UploadAsync(TestUser user, Guid? id = null, byte[]? bytes = null)
    {
        var image = new ByteArrayContent(bytes ?? Jpeg);
        image.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
        var form = new MultipartFormDataContent { { image, "file", "me.jpg" } };
        if (id is not null)
            form.Add(new StringContent(id.ToString()!), "id");
        return user.Client.PostAsync("/api/v1/me/face/samples", form);
    }

    private static async Task<FaceSyncDto> SyncAsync(TestDevice device, string model = "Facenet512") =>
        await (await device.Client.GetAsync($"/api/v1/devices/me/face-sync?model={model}")).ReadAsync<FaceSyncDto>();

    private async Task<TestUser> ConsentedUserAsync()
    {
        var user = await RegisterAsync(firstName: "Ola", lastName: "Nowak");
        await (await user.Client.PostAsync("/api/v1/me/face/consent", null)).ShouldBe(HttpStatusCode.OK);
        return user;
    }

    [Fact]
    public async Task Consent_CreatesProfileOnce()
    {
        var user = await RegisterAsync();
        Assert.False((await user.Client.GetJsonAsync<MyFaceDto>("/api/v1/me/face")).HasProfile);

        var first = await (await user.Client.PostAsync("/api/v1/me/face/consent", null)).ReadAsync<MyFaceDto>();
        var second = await (await user.Client.PostAsync("/api/v1/me/face/consent", null)).ReadAsync<MyFaceDto>();

        Assert.True(first.HasProfile && first.ConsentAt is not null);
        Assert.Equal(first.ConsentAt!.Value, second.ConsentAt!.Value, TimeSpan.FromMilliseconds(1)); // druga zgoda nie zmienia daty
        Assert.Equal(1, await WithDbAsync(db => db.FaceIdentities.CountAsync(i => i.UserId == user.Id)));
    }

    [Fact]
    public async Task Upload_WithoutConsent_Returns403()
    {
        var user = await RegisterAsync();

        await (await UploadAsync(user)).ShouldFail(HttpStatusCode.Forbidden, "consent_required");
    }

    [Fact]
    public async Task PendingSample_ProcessedOnce_SharedWithAllFamilies()
    {
        // Domownik należy do dwóch rodzin, każda ma własną stację.
        var ownerA = await RegisterAsync();
        var familyA = await CreateFamilyAsync(ownerA, "Dom");
        var deviceA = await PairDeviceAsync(ownerA, familyA);
        var ownerB = await RegisterAsync();
        var familyB = await CreateFamilyAsync(ownerB, "Działka");
        var deviceB = await PairDeviceAsync(ownerB, familyB);
        var member = await AddMemberAsync(ownerA, familyA);
        var code = (await (await ownerB.Client.PostJsonAsync($"/api/v1/families/{familyB}/invitations", new { role = "Member" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created)).Code;
        await (await member.Client.PostJsonAsync("/api/v1/families/join", new { code })).ShouldBe(HttpStatusCode.OK);
        await (await member.Client.PostJsonAsync("/api/v1/me/push-tokens", new { token = "member-phone", platform = "Android" }))
            .ShouldBe(HttpStatusCode.NoContent);
        await (await member.Client.PostAsync("/api/v1/me/face/consent", null)).ShouldBe(HttpStatusCode.OK);

        var uploaded = await (await UploadAsync(member)).ReadAsync<MyFaceSampleDto>(HttpStatusCode.Created);
        Assert.Equal(FaceSampleStatus.Pending, uploaded.Status);

        // Obie stacje widzą zdjęcie do przetworzenia.
        foreach (var device in new[] { deviceA, deviceB })
        {
            var pending = Assert.Single(Assert.Single((await SyncAsync(device)).Identities).Samples);
            Assert.Equal((uploaded.Id, FaceSampleStatus.Pending, true), (pending.Id, pending.Status, pending.NeedsEmbeddings));
        }

        // Stacja A przetwarza — stacja B dostaje gotowe wektory, właściciel dostaje push.
        await (await deviceA.Client.PostJsonAsync($"/api/v1/devices/me/face-samples/{uploaded.Id}/result", new
        {
            status = "Accepted", model = "Facenet512", embeddings = new[] { new { variant = "original", vector = Vector() } },
        })).ShouldBe(HttpStatusCode.OK);

        var atB = Assert.Single(Assert.Single((await SyncAsync(deviceB)).Identities).Samples);
        Assert.Equal(FaceSampleStatus.Accepted, atB.Status);
        Assert.False(atB.NeedsEmbeddings);
        Assert.Equal(512, Assert.Single(atB.Embeddings).Vector.Length);

        var mine = Assert.Single(await member.Client.GetJsonAsync<List<MyFaceSampleDto>>("/api/v1/me/face/samples"));
        Assert.Equal(FaceSampleStatus.Accepted, mine.Status);
        var push = await Factory.Push.WaitForAsync(p => p.Message.Data["type"] == "face_sample");
        Assert.Equal(["member-phone"], push.Tokens);
        Assert.Equal("Zdjęcie twarzy przyjęte", push.Message.Title);

        var image = await Anonymous().GetAsync(mine.ImageUrl);
        Assert.Equal(Jpeg, await image.Content.ReadAsByteArrayAsync());
    }

    [Fact]
    public async Task Upload_IsIdempotentById()
    {
        var user = await ConsentedUserAsync();
        var id = Guid.CreateVersion7();

        await (await UploadAsync(user, id)).ShouldBe(HttpStatusCode.Created);
        await (await UploadAsync(user, id)).ShouldBe(HttpStatusCode.OK);

        Assert.Single(await user.Client.GetJsonAsync<List<MyFaceSampleDto>>("/api/v1/me/face/samples"));
    }

    [Fact]
    public async Task Upload_ContentNotAnImage_Returns415()
    {
        var user = await ConsentedUserAsync();

        var response = await UploadAsync(user, bytes: "to nie jest obraz"u8.ToArray());

        await response.ShouldFail(HttpStatusCode.UnsupportedMediaType, "unsupported_media_type");
    }

    [Fact]
    public async Task Upload_LimitOfTenSamples()
    {
        var user = await ConsentedUserAsync();
        for (var i = 0; i < 10; i++)
            await (await UploadAsync(user)).ShouldBe(HttpStatusCode.Created);

        await (await UploadAsync(user)).ShouldFail(HttpStatusCode.Conflict, "sample_limit");
    }

    [Fact]
    public async Task DeleteSample_OfOtherUser_Returns404()
    {
        var owner = await ConsentedUserAsync();
        var sample = await (await UploadAsync(owner)).ReadAsync<MyFaceSampleDto>(HttpStatusCode.Created);
        var other = await ConsentedUserAsync();

        await (await other.Client.DeleteAsync($"/api/v1/me/face/samples/{sample.Id}")).ShouldFail(HttpStatusCode.NotFound, "not_found");
        await (await owner.Client.DeleteAsync($"/api/v1/me/face/samples/{sample.Id}")).ShouldBe(HttpStatusCode.NoContent);
        Assert.Empty(await owner.Client.GetJsonAsync<List<MyFaceSampleDto>>("/api/v1/me/face/samples"));
    }

    [Fact]
    public async Task DeleteAll_RemovesBiometricDataEverywhere()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);
        await (await owner.Client.PostAsync("/api/v1/me/face/consent", null)).ShouldBe(HttpStatusCode.OK);
        await (await UploadAsync(owner)).ShouldBe(HttpStatusCode.Created);
        Assert.Single((await SyncAsync(device)).Identities);

        await (await owner.Client.DeleteAsync("/api/v1/me/face")).ShouldBe(HttpStatusCode.NoContent);

        Assert.Empty((await SyncAsync(device)).Identities);
        Assert.False((await owner.Client.GetJsonAsync<MyFaceDto>("/api/v1/me/face")).HasProfile);
        Assert.False(await WithDbAsync(db => db.StoredFiles.AnyAsync()));
    }

    [Fact]
    public async Task StationsAvailable_ReflectsHeartbeat()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);
        Assert.False((await owner.Client.GetJsonAsync<MyFaceDto>("/api/v1/me/face")).StationsAvailable);

        await (await device.Client.PutJsonAsync("/api/v1/devices/me/heartbeat", new { appVersion = "2.0.0" })).ShouldBe(HttpStatusCode.NoContent);

        Assert.True((await owner.Client.GetJsonAsync<MyFaceDto>("/api/v1/me/face")).StationsAvailable);
    }
}
