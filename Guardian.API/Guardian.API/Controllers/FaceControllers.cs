using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>Profile twarzy rodziny (zarządzanie przez administratora).</summary>
[ApiController]
[Route("api/v1/families/{familyId:guid}/face-identities")]
[Authorize]
[Tags("Twarze")]
public sealed class FaceIdentitiesController(FaceIdentityService identities) : ControllerBase
{
    /// <summary>Profile rozpoznawane przez rodzinę: rodzinne i członków (Member).</summary>
    [HttpGet]
    public async Task<ActionResult<IReadOnlyList<FaceIdentityDto>>> List(Guid familyId, CancellationToken ct) =>
        Ok(await identities.ListAsync(familyId, User.GetUserId(), ct));

    /// <summary>Nowy profil: <c>displayName</c> (osoba bez konta) albo <c>userId</c> (członek; istniejący profil → 200).</summary>
    [HttpPost]
    [ProducesResponseType<FaceIdentityDto>(StatusCodes.Status201Created)]
    [ProducesResponseType<FaceIdentityDto>(StatusCodes.Status200OK)]
    public async Task<ActionResult<FaceIdentityDto>> Create(Guid familyId, CreateFaceIdentityRequest request, CancellationToken ct)
    {
        var (identity, created) = await identities.CreateAsync(familyId, User.GetUserId(), request, ct);
        return created ? StatusCode(StatusCodes.Status201Created, identity) : Ok(identity);
    }

    /// <summary>Zmiana nazwy profilu rodzinnego (Admin).</summary>
    [HttpPatch("{identityId:guid}")]
    public async Task<ActionResult<FaceIdentityDto>> Rename(Guid familyId, Guid identityId, UpdateFaceIdentityRequest request,
        CancellationToken ct) =>
        Ok(await identities.RenameAsync(familyId, User.GetUserId(), identityId, request, ct));

    /// <summary>Usunięcie profilu rodzinnego razem ze zdjęciami (Admin).</summary>
    [HttpDelete("{identityId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Delete(Guid familyId, Guid identityId, CancellationToken ct)
    {
        await identities.DeleteAsync(familyId, User.GetUserId(), identityId, ct);
        return NoContent();
    }
}

/// <summary>Twarze z perspektywy stacji: wysyłka zdjęć z embeddingami i synchronizacja bazy twarzy.</summary>
[ApiController]
[Route("api/v1/devices/me")]
[Authorize(Policy = AuthConstants.DevicePolicy)]
[Tags("Stacja")]
public sealed class DeviceFacesController(FaceSampleService samples, FaceSyncService sync) : ControllerBase
{
    /// <summary>Zdjęcie (JPEG/PNG ≤ 5 MB) z embeddingami w części <c>metadata</c>. Ponowienie z tym samym id → 200.</summary>
    [HttpPost("face-samples")]
    [Consumes("multipart/form-data")]
    [ProducesResponseType<FaceSampleDto>(StatusCodes.Status201Created)]
    [ProducesResponseType<FaceSampleDto>(StatusCodes.Status200OK)]
    public async Task<ActionResult<FaceSampleDto>> Upload(IFormFile? file, [FromForm] string? metadata, CancellationToken ct)
    {
        var (sample, created) = await samples.UploadAsync(User.GetFamilyId(), User.GetDeviceId(), file, metadata, ct);
        return created ? StatusCode(StatusCodes.Status201Created, sample) : Ok(sample);
    }

    [HttpDelete("face-samples/{sampleId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Delete(Guid sampleId, CancellationToken ct)
    {
        await samples.DeleteAsync(User.GetFamilyId(), sampleId, ct);
        return NoContent();
    }

    /// <summary>Plik zdjęcia do przetworzenia (Pending) lub do policzenia brakujących embeddingów.</summary>
    [HttpGet("face-samples/{sampleId:guid}/file")]
    public async Task<IActionResult> GetFile(Guid sampleId, CancellationToken ct)
    {
        var (content, contentType) = await samples.OpenFileAsync(User.GetFamilyId(), sampleId, ct);
        return File(content, contentType);
    }

    /// <summary>Wynik przetwarzania zdjęcia Pending; ponowne wysłanie → 409 <c>sample_already_processed</c>.</summary>
    [HttpPost("face-samples/{sampleId:guid}/result")]
    public async Task<ActionResult<FaceSampleDto>> Result(Guid sampleId, FaceSampleResultRequest request, CancellationToken ct) =>
        Ok(await samples.SubmitResultAsync(User.GetFamilyId(), User.GetDeviceId(), sampleId, request, ct));

    /// <summary>Brakujące embeddingi przyjętego zdjęcia (<c>needsEmbeddings</c> w migawce).</summary>
    [HttpPut("face-samples/{sampleId:guid}/embeddings")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> PutEmbeddings(Guid sampleId, PutEmbeddingsRequest request, CancellationToken ct)
    {
        await samples.PutEmbeddingsAsync(User.GetFamilyId(), sampleId, request, ct);
        return NoContent();
    }

    /// <summary>Migawka bazy twarzy rodziny; 304, gdy <c>version</c> jest aktualna.</summary>
    [HttpGet("face-sync")]
    [ProducesResponseType<FaceSyncDto>(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status304NotModified)]
    public async Task<IActionResult> FaceSync([FromQuery] int? version, CancellationToken ct)
    {
        var snapshot = await sync.GetSnapshotAsync(User.GetFamilyId(), version, ct);
        return snapshot is null ? StatusCode(StatusCodes.Status304NotModified) : Ok(snapshot);
    }
}
