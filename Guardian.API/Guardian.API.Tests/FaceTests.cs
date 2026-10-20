using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Tests.Infrastructure;

namespace Guardian.API.Tests;

public sealed class FaceTests(ApiFactory factory) : ApiTestBase(factory)
{
    private const string Model = "Facenet512";
    private static readonly byte[] JpegBytes = [0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 0xFF, 0xD9];

    private sealed record Setup(TestUser Owner, Guid FamilyId, TestDevice Device);

    private async Task<Setup> SetupAsync()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        return new Setup(owner, familyId, await PairDeviceAsync(owner, familyId));
    }

    private static async Task<FaceIdentityDto> CreateIdentityAsync(TestUser admin, Guid familyId, object body, HttpStatusCode expected = HttpStatusCode.Created) =>
        await (await admin.Client.PostJsonAsync($"/api/v1/families/{familyId}/face-identities", body)).ReadAsync<FaceIdentityDto>(expected);

    private static Task<HttpResponseMessage> UploadSampleAsync(TestDevice device, Guid sampleId, Guid identityId, object[]? embeddings = null,
        string contentType = "image/jpeg")
    {
        embeddings ??= [new { variant = "original", vector = Vector() }, new { variant = "low_res", vector = Vector(seed: 0.5f) }];
        var metadata = JsonSerializer.Serialize(new { id = sampleId, identityId, model = Model, embeddings }, HttpExtensions.Json);
        var image = new ByteArrayContent(JpegBytes);
        image.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        var form = new MultipartFormDataContent { { image, "file", "face.jpg" }, { new StringContent(metadata), "metadata" } };
        return device.Client.PostAsync("/api/v1/devices/me/face-samples", form);
    }

    private static Task<HttpResponseMessage> SyncAsync(TestDevice device, int? version = null, string model = Model) =>
        device.Client.GetAsync($"/api/v1/devices/me/face-sync?model={model}" + (version is null ? "" : $"&version={version}"));

    /// <summary>Zdjęcie dodane np. z telefonu (etap 3) — czeka na przetworzenie przez stację.</summary>
    private Task<Guid> InsertPendingSampleAsync(Guid identityId) => WithDbAsync(async db =>
    {
        var sample = new FaceSample
        {
            IdentityId = identityId,
            Source = FaceSampleSource.Mobile,
            File = new StoredFile { ObjectKey = $"faces/{identityId}/{Guid.NewGuid()}.jpg", ContentType = "image/jpeg", UploadedAt = DateTime.UtcNow },
        };
        db.FaceSamples.Add(sample);
        await db.SaveChangesAsync();
        return sample.Id;
    });

    [Fact]
    public async Task UploadSample_IsIdempotent_AndAppearsInSnapshot()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var sampleId = Guid.CreateVersion7();

        var first = await UploadSampleAsync(s.Device, sampleId, identity.Id);
        var retry = await UploadSampleAsync(s.Device, sampleId, identity.Id);

        Assert.Equal(FaceSampleStatus.Accepted, (await first.ReadAsync<FaceSampleDto>(HttpStatusCode.Created)).Status);
        await retry.ShouldBe(HttpStatusCode.OK);

        var snapshot = await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>();
        var syncedIdentity = Assert.Single(snapshot.Identities);
        Assert.Equal("Family", syncedIdentity.Kind);
        var sample = Assert.Single(syncedIdentity.Samples);
        Assert.Equal(sampleId, sample.Id);
        Assert.Equal(2, sample.Embeddings.Count);
        Assert.False(sample.NeedsEmbeddings);
        Assert.Equal(512, sample.Embeddings[0].Vector.Length);

        var image = await s.Device.Client.GetAsync($"/api/v1/devices/me/face-samples/{sampleId}/file");
        Assert.Equal(JpegBytes, await image.Content.ReadAsByteArrayAsync());
    }

    [Fact]
    public async Task FaceSync_Returns304ForCurrentVersion_AndNewSnapshotAfterChange()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var version = (await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Version;

        await (await SyncAsync(s.Device, version)).ShouldBe(HttpStatusCode.NotModified);
        await (await UploadSampleAsync(s.Device, Guid.CreateVersion7(), identity.Id)).ShouldBe(HttpStatusCode.Created);

        var updated = await (await SyncAsync(s.Device, version)).ReadAsync<FaceSyncDto>();
        Assert.True(updated.Version > version);
        Assert.Single(Assert.Single(updated.Identities).Samples);
    }

    [Fact]
    public async Task FaceSync_OtherModel_NeedsEmbeddings()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var sampleId = Guid.CreateVersion7();
        await (await UploadSampleAsync(s.Device, sampleId, identity.Id)).ShouldBe(HttpStatusCode.Created);

        var facenet = await (await SyncAsync(s.Device, model: "Facenet")).ReadAsync<FaceSyncDto>();
        var sample = Assert.Single(Assert.Single(facenet.Identities).Samples);
        Assert.Empty(sample.Embeddings);
        Assert.True(sample.NeedsEmbeddings);

        var put = await s.Device.Client.PutJsonAsync($"/api/v1/devices/me/face-samples/{sampleId}/embeddings",
            new { model = "Facenet", embeddings = new[] { new { variant = "original", vector = Vector(128) } } });
        await put.ShouldBe(HttpStatusCode.NoContent);

        var after = await (await SyncAsync(s.Device, model: "Facenet")).ReadAsync<FaceSyncDto>();
        var updated = Assert.Single(Assert.Single(after.Identities).Samples);
        Assert.Equal(128, Assert.Single(updated.Embeddings).Vector.Length);
        Assert.False(updated.NeedsEmbeddings);
    }

    [Theory]
    [InlineData(32, 32)]   // za krótki wektor
    [InlineData(512, 128)] // różne długości w jednym modelu
    public async Task UploadSample_InvalidVectors_Returns400(int firstLength, int secondLength)
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });

        var response = await UploadSampleAsync(s.Device, Guid.CreateVersion7(), identity.Id,
            [new { variant = "original", vector = Vector(firstLength) }, new { variant = "low_res", vector = Vector(secondLength) }]);

        await response.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
    }

    [Fact]
    public async Task UploadSample_WrongContentType_Returns415()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });

        var response = await UploadSampleAsync(s.Device, Guid.CreateVersion7(), identity.Id, contentType: "image/gif");

        await response.ShouldFail(HttpStatusCode.UnsupportedMediaType, "unsupported_media_type");
    }

    [Fact]
    public async Task Device_CannotTouchOtherFamilyIdentity()
    {
        var s = await SetupAsync();
        var otherOwner = await RegisterAsync();
        var otherFamilyId = await CreateFamilyAsync(otherOwner);
        var foreignIdentity = await CreateIdentityAsync(otherOwner, otherFamilyId, new { displayName = "Obcy" });

        var response = await UploadSampleAsync(s.Device, Guid.CreateVersion7(), foreignIdentity.Id);

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
        Assert.Empty((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities);
    }

    [Fact]
    public async Task UserProfile_InScopeOnlyWhileMember()
    {
        var s = await SetupAsync();
        var member = await AddMemberAsync(s.Owner, s.FamilyId);

        var created = await CreateIdentityAsync(s.Owner, s.FamilyId, new { userId = member.Id });
        var again = await CreateIdentityAsync(s.Owner, s.FamilyId, new { userId = member.Id }, HttpStatusCode.OK);
        Assert.Equal(created.Id, again.Id);
        Assert.Equal("User", created.Kind);
        await (await UploadSampleAsync(s.Device, Guid.CreateVersion7(), created.Id)).ShouldBe(HttpStatusCode.Created);

        var rename = await s.Owner.Client.PatchJsonAsync($"/api/v1/families/{s.FamilyId}/face-identities/{created.Id}", new { displayName = "X" });
        await rename.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");

        Assert.Single((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities);
        await (await s.Owner.Client.DeleteAsync($"/api/v1/families/{s.FamilyId}/members/{member.Id}")).ShouldBe(HttpStatusCode.NoContent);
        Assert.Empty((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities);
    }

    [Fact]
    public async Task UserProfileVectors_ReachSecondFamilyWithoutRecomputation()
    {
        // Rodzina A: stacja A liczy wektory zdjęcia domownika.
        var a = await SetupAsync();
        var member = await AddMemberAsync(a.Owner, a.FamilyId);
        var identity = await CreateIdentityAsync(a.Owner, a.FamilyId, new { userId = member.Id });
        var sampleId = Guid.CreateVersion7();
        await (await UploadSampleAsync(a.Device, sampleId, identity.Id)).ShouldBe(HttpStatusCode.Created);

        // Rodzina B z własną stacją — domownik jeszcze do niej nie należy.
        var b = await SetupAsync();
        var before = await (await SyncAsync(b.Device)).ReadAsync<FaceSyncDto>();
        Assert.Empty(before.Identities);

        var invitation = await (await b.Owner.Client.PostJsonAsync($"/api/v1/families/{b.FamilyId}/invitations", new { role = "Member" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created);
        await (await member.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code })).ShouldBe(HttpStatusCode.OK);

        // Stacja B przy najbliższej synchronizacji dostaje nową wersję z gotowymi wektorami.
        var after = await (await SyncAsync(b.Device, before.Version)).ReadAsync<FaceSyncDto>();
        Assert.True(after.Version > before.Version);
        var shared = Assert.Single(after.Identities);
        Assert.Equal((identity.Id, "User", member.Id), (shared.Id, shared.Kind, shared.UserId));
        var sample = Assert.Single(shared.Samples);
        Assert.Equal(sampleId, sample.Id);
        Assert.False(sample.NeedsEmbeddings);
        Assert.Equal(["low_res", "original"], sample.Embeddings.Select(e => e.Variant).Order());
        Assert.Equal(512, sample.Embeddings[0].Vector.Length);

        // Inny model: stacja B musi policzyć wektory raz, potem dostają je wszystkie stacje.
        var otherModel = await (await SyncAsync(b.Device, model: "Facenet")).ReadAsync<FaceSyncDto>();
        Assert.True(Assert.Single(Assert.Single(otherModel.Identities).Samples).NeedsEmbeddings);
    }

    [Fact]
    public async Task CreateIdentity_ForNonMember_Returns404()
    {
        var s = await SetupAsync();
        var stranger = await RegisterAsync();

        var response = await s.Owner.Client.PostJsonAsync($"/api/v1/families/{s.FamilyId}/face-identities", new { userId = stranger.Id });

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task PendingSample_ResultOnlyOnce()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var sampleId = await InsertPendingSampleAsync(identity.Id);

        var pending = Assert.Single(Assert.Single((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities).Samples);
        Assert.Equal(FaceSampleStatus.Pending, pending.Status);
        Assert.True(pending.NeedsEmbeddings);

        var accepted = await s.Device.Client.PostJsonAsync($"/api/v1/devices/me/face-samples/{sampleId}/result", new
        {
            status = "Accepted", model = Model, embeddings = new[] { new { variant = "original", vector = Vector() } },
        });
        var again = await s.Device.Client.PostJsonAsync($"/api/v1/devices/me/face-samples/{sampleId}/result", new
        {
            status = "Rejected", rejectionReason = "Nie wykryto twarzy",
        });

        Assert.Equal(FaceSampleStatus.Accepted, (await accepted.ReadAsync<FaceSampleDto>()).Status);
        await again.ShouldFail(HttpStatusCode.Conflict, "sample_already_processed");
    }

    [Fact]
    public async Task RejectedSample_IsNotSynced()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var sampleId = await InsertPendingSampleAsync(identity.Id);

        await (await s.Device.Client.PostJsonAsync($"/api/v1/devices/me/face-samples/{sampleId}/result",
            new { status = "Rejected", rejectionReason = "Nie wykryto twarzy" })).ShouldBe(HttpStatusCode.OK);

        Assert.Empty(Assert.Single((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities).Samples);
        var listed = Assert.Single(await s.Owner.Client.GetJsonAsync<List<FaceIdentityDto>>($"/api/v1/families/{s.FamilyId}/face-identities"));
        Assert.Equal((1, 0, 0), (listed.SamplesCount, listed.AcceptedCount, listed.PendingCount));
    }

    [Fact]
    public async Task DeleteSampleAndIdentity()
    {
        var s = await SetupAsync();
        var identity = await CreateIdentityAsync(s.Owner, s.FamilyId, new { displayName = "Babcia" });
        var sampleId = Guid.CreateVersion7();
        await (await UploadSampleAsync(s.Device, sampleId, identity.Id)).ShouldBe(HttpStatusCode.Created);
        await (await UploadSampleAsync(s.Device, Guid.CreateVersion7(), identity.Id)).ShouldBe(HttpStatusCode.Created);

        await (await s.Device.Client.DeleteAsync($"/api/v1/devices/me/face-samples/{sampleId}")).ShouldBe(HttpStatusCode.NoContent);
        Assert.Single(Assert.Single((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities).Samples);

        await (await s.Owner.Client.DeleteAsync($"/api/v1/families/{s.FamilyId}/face-identities/{identity.Id}")).ShouldBe(HttpStatusCode.NoContent);
        Assert.Empty((await (await SyncAsync(s.Device)).ReadAsync<FaceSyncDto>()).Identities);
    }
}
