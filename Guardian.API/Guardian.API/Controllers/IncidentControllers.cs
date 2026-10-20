using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>Zgłaszanie incydentów i wysyłka nagrań przez stację.</summary>
[ApiController]
[Route("api/v1/devices/me/incidents")]
[Authorize(Policy = AuthConstants.DevicePolicy)]
[Tags("Stacja")]
public sealed class DeviceIncidentsController(IncidentService incidents) : ControllerBase
{
    /// <summary>Górny limit żądania w Kestrel; właściwy limit pliku (Storage:MaxVideoBytes) sprawdza magazyn.</summary>
    private const long MaxVideoRequestBytes = 210L * 1024 * 1024;

    /// <summary>Zapis incydentu; idempotentny po <c>id</c> (ponowienie → 200, id innej stacji → 409).</summary>
    [HttpPost]
    [ProducesResponseType<IncidentDto>(StatusCodes.Status201Created)]
    [ProducesResponseType<IncidentDto>(StatusCodes.Status200OK)]
    public async Task<ActionResult<IncidentDto>> Create(CreateIncidentRequest request, CancellationToken ct)
    {
        var (incident, created) = await incidents.CreateAsync(User.GetFamilyId(), User.GetDeviceId(), request, ct);
        return created ? StatusCode(StatusCodes.Status201Created, incident) : Ok(incident);
    }

    /// <summary>Nagranie jako surowe body (<c>video/mp4</c>, ≤ 200 MB), zapisywane strumieniowo.</summary>
    [HttpPut("{incidentId:guid}/video")]
    [RequestSizeLimit(MaxVideoRequestBytes)]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> UploadVideo(Guid incidentId, CancellationToken ct)
    {
        await incidents.UploadVideoAsync(User.GetDeviceId(), incidentId, Request.ContentType, Request.ContentLength, Request.Body, ct);
        return NoContent();
    }

    /// <summary>Miniatura jako surowe body (<c>image/jpeg</c>, ≤ 2 MB).</summary>
    [HttpPut("{incidentId:guid}/thumbnail")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> UploadThumbnail(Guid incidentId, CancellationToken ct)
    {
        await incidents.UploadThumbnailAsync(User.GetDeviceId(), incidentId, Request.ContentType, Request.ContentLength, Request.Body, ct);
        return NoContent();
    }
}

/// <summary>Przeglądanie i oznaczanie incydentów przez członków rodziny.</summary>
[ApiController]
[Route("api/v1/incidents")]
[Authorize]
[Tags("Incydenty")]
public sealed class IncidentsController(IncidentService incidents) : ControllerBase
{
    /// <summary>
    /// Lista malejąco od najnowszych. Bez <c>familyId</c>: wszystkie rodziny użytkownika.
    /// Kolejna strona: <c>before = nextCursor</c>. <c>unreadOnly</c>: tylko nieprzeczytane przez użytkownika.
    /// </summary>
    [HttpGet]
    public async Task<ActionResult<IncidentPageDto>> List([FromQuery] Guid? familyId, [FromQuery] IncidentStatus? status,
        [FromQuery] bool unreadOnly, [FromQuery] Guid? before, [FromQuery] int? limit, CancellationToken ct) =>
        Ok(await incidents.ListAsync(User.GetUserId(), familyId, status, unreadOnly, before, limit, ct));

    /// <summary>Liczba nieprzeczytanych zdarzeń (łącznie i w każdej rodzinie) — plakietka w aplikacji.</summary>
    [HttpGet("unread-count")]
    public async Task<ActionResult<UnreadCountDto>> UnreadCount(CancellationToken ct) =>
        Ok(await incidents.UnreadCountAsync(User.GetUserId(), ct));

    /// <summary>Oznacza zdarzenie jako przeczytane przez zalogowanego użytkownika (idempotentne).</summary>
    [HttpPost("{incidentId:guid}/read")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> MarkRead(Guid incidentId, CancellationToken ct)
    {
        await incidents.MarkReadAsync(User.GetUserId(), incidentId, ct);
        return NoContent();
    }

    /// <summary>Oznacza wszystkie widoczne zdarzenia (opcjonalnie jednej rodziny) jako przeczytane.</summary>
    [HttpPost("read-all")]
    public async Task<ActionResult<MarkAllReadResponse>> MarkAllRead([FromQuery] Guid? familyId, CancellationToken ct) =>
        Ok(await incidents.MarkAllReadAsync(User.GetUserId(), familyId, ct));

    [HttpGet("{incidentId:guid}")]
    public async Task<ActionResult<IncidentDetailsDto>> Get(Guid incidentId, CancellationToken ct) =>
        Ok(await incidents.GetAsync(User.GetUserId(), incidentId, ct));

    /// <summary>Podpisany URL do nagrania (ważny ok. 15 min, obsługuje przewijanie przez Range).</summary>
    [HttpGet("{incidentId:guid}/video-url")]
    public async Task<ActionResult<FileUrlDto>> VideoUrl(Guid incidentId, CancellationToken ct) =>
        Ok(await incidents.GetVideoUrlAsync(User.GetUserId(), incidentId, ct));

    /// <summary>Oznaczenie: Confirmed / FalseAlarm / New.</summary>
    [HttpPatch("{incidentId:guid}/status")]
    public async Task<ActionResult<IncidentDetailsDto>> UpdateStatus(Guid incidentId, UpdateIncidentStatusRequest request,
        CancellationToken ct) =>
        Ok(await incidents.UpdateStatusAsync(User.GetUserId(), incidentId, request, ct));

    /// <summary>Usuwa incydent i jego pliki (Admin).</summary>
    [HttpDelete("{incidentId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Delete(Guid incidentId, CancellationToken ct)
    {
        await incidents.DeleteAsync(User.GetUserId(), incidentId, ct);
        return NoContent();
    }
}

/// <summary>Pobieranie plików przez podpisane URL-e (podpis zastępuje logowanie).</summary>
[ApiController]
[Route("api/v1/files")]
[AllowAnonymous]
[Tags("Pliki")]
public sealed class FilesController(FileService files) : ControllerBase
{
    [HttpGet("{fileId:guid}")]
    public async Task<IActionResult> Get(Guid fileId, [FromQuery] long exp, [FromQuery] string? sig, CancellationToken ct)
    {
        var (content, contentType, maxAge) = await files.OpenSignedAsync(fileId, exp, sig, ct);
        Response.Headers.CacheControl = $"private, max-age={(int)Math.Max(0, maxAge.TotalSeconds)}";
        return File(content, contentType, enableRangeProcessing: true);
    }
}
