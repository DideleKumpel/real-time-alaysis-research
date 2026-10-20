using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>„Moja twarz”: zgoda, zdjęcia z telefonu (przetwarza je stacja), usunięcie danych biometrycznych.</summary>
[ApiController]
[Route("api/v1/me/face")]
[Authorize]
[Tags("Moja twarz")]
public sealed class MyFaceController(MyFaceService myFace) : ControllerBase
{
    /// <summary>Stan profilu: zgoda, liczba zdjęć w każdym stanie, czy działa stacja, która je przetworzy.</summary>
    [HttpGet]
    public async Task<ActionResult<MyFaceDto>> Get(CancellationToken ct) =>
        Ok(await myFace.GetAsync(User.GetUserId(), ct));

    /// <summary>Zgoda na przetwarzanie danych biometrycznych (idempotentne).</summary>
    [HttpPost("consent")]
    public async Task<ActionResult<MyFaceDto>> Consent(CancellationToken ct) =>
        Ok(await myFace.ConsentAsync(User.GetUserId(), ct));

    [HttpGet("samples")]
    public async Task<ActionResult<IReadOnlyList<MyFaceSampleDto>>> Samples(CancellationToken ct) =>
        Ok(await myFace.ListSamplesAsync(User.GetUserId(), ct));

    /// <summary>Zdjęcie twarzy (JPEG/PNG ≤ 5 MB) → status Pending. Opcjonalne <c>id</c> (UUID v7) chroni przed duplikatem przy ponowieniu.</summary>
    [HttpPost("samples")]
    [Consumes("multipart/form-data")]
    [ProducesResponseType<MyFaceSampleDto>(StatusCodes.Status201Created)]
    [ProducesResponseType<MyFaceSampleDto>(StatusCodes.Status200OK)]
    public async Task<ActionResult<MyFaceSampleDto>> Upload(IFormFile? file, [FromForm] Guid? id, CancellationToken ct)
    {
        var (sample, created) = await myFace.UploadAsync(User.GetUserId(), file, id, ct);
        return created ? StatusCode(StatusCodes.Status201Created, sample) : Ok(sample);
    }

    [HttpDelete("samples/{sampleId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> DeleteSample(Guid sampleId, CancellationToken ct)
    {
        await myFace.DeleteSampleAsync(User.GetUserId(), sampleId, ct);
        return NoContent();
    }

    /// <summary>Usuwa profil twarzy, wszystkie zdjęcia, pliki i wektory (wycofanie zgody).</summary>
    [HttpDelete]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> DeleteAll(CancellationToken ct)
    {
        await myFace.DeleteAllAsync(User.GetUserId(), ct);
        return NoContent();
    }
}

/// <summary>Rejestracja telefonu do powiadomień push (Firebase Cloud Messaging).</summary>
[ApiController]
[Route("api/v1/me/push-tokens")]
[Authorize]
[Tags("Powiadomienia")]
public sealed class PushTokensController(PushTokenService tokens) : ControllerBase
{
    [HttpPost]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Register(RegisterPushTokenRequest request, CancellationToken ct)
    {
        await tokens.RegisterAsync(User.GetUserId(), request, ct);
        return NoContent();
    }

    /// <summary>Przy wylogowaniu (idempotentne).</summary>
    [HttpDelete("{token}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Unregister(string token, CancellationToken ct)
    {
        await tokens.UnregisterAsync(User.GetUserId(), token, ct);
        return NoContent();
    }
}
