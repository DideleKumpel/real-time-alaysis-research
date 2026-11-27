using System.Net;
using System.Net.Http.Headers;
using Guardian.API.Data;
using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Services;
using Microsoft.Extensions.DependencyInjection;

namespace Guardian.API.Tests.Infrastructure;

public sealed record TestUser(HttpClient Client, AuthResponse Auth, string Email, string Password)
{
    public Guid Id => Auth.User.Id;
}

public sealed record TestDevice(HttpClient Client, PairDeviceResponse Pairing)
{
    public Guid Id => Pairing.DeviceId;
}

[Collection(ApiCollection.Name)]
public abstract class ApiTestBase(ApiFactory factory) : IAsyncLifetime
{
    protected const string Password = "Password123!";

    protected ApiFactory Factory { get; } = factory;

    public Task InitializeAsync() => Factory.ResetDatabaseAsync();

    public Task DisposeAsync() => Task.CompletedTask;

    protected HttpClient Anonymous() => Factory.CreateClient();

    protected HttpClient WithBearer(string accessToken)
    {
        var client = Factory.CreateClient();
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", accessToken);
        return client;
    }

    protected HttpClient WithDeviceKey(string apiKey)
    {
        var client = Factory.CreateClient();
        client.DefaultRequestHeaders.Add(AuthConstants.DeviceKeyHeader, apiKey);
        return client;
    }

    protected async Task<TestUser> RegisterAsync(string? email = null, string firstName = "Jan", string lastName = "Kowalski")
    {
        email ??= $"user-{Guid.NewGuid():N}@example.com";
        var response = await Anonymous().PostJsonAsync("/api/v1/auth/register",
            new { email, password = Password, firstName, lastName });
        var auth = await response.ReadAsync<AuthResponse>(HttpStatusCode.Created);
        return new TestUser(WithBearer(auth.AccessToken), auth, email, Password);
    }

    protected async Task<TestUser> LoginAsync(string email, string password = Password)
    {
        var response = await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email, password });
        var auth = await response.ReadAsync<AuthResponse>();
        return new TestUser(WithBearer(auth.AccessToken), auth, email, password);
    }

    protected async Task<Guid> CreateFamilyAsync(TestUser owner, string name = "Dom")
    {
        var response = await owner.Client.PostJsonAsync("/api/v1/families", new { name });
        return (await response.ReadAsync<FamilyDto>(HttpStatusCode.Created)).Id;
    }

    /// <summary>Administrator zakłada konto domownikowi, a test loguje się na nie.</summary>
    protected async Task<TestUser> AddMemberAsync(TestUser admin, Guid familyId, FamilyRole role = FamilyRole.Member,
        string firstName = "Ola")
    {
        var email = $"member-{Guid.NewGuid():N}@example.com";
        var response = await admin.Client.PostJsonAsync($"/api/v1/families/{familyId}/members",
            new { email, firstName, lastName = "Nowak", password = Password, role });
        await response.ShouldBe(HttpStatusCode.Created);
        return await LoginAsync(email);
    }

    protected async Task<TestDevice> PairDeviceAsync(TestUser admin, Guid familyId, string name = "Komputer salon")
    {
        var response = await admin.Client.PostJsonAsync($"/api/v1/families/{familyId}/devices", new { name });
        var pairing = await response.ReadAsync<PairDeviceResponse>(HttpStatusCode.Created);
        return new TestDevice(WithDeviceKey(pairing.ApiKey), pairing);
    }

    protected async Task WithDbAsync(Func<GuardianDbContext, Task> action)
    {
        using var scope = Factory.Services.CreateScope();
        await action(scope.ServiceProvider.GetRequiredService<GuardianDbContext>());
    }

    protected async Task<T> WithDbAsync<T>(Func<GuardianDbContext, Task<T>> action)
    {
        using var scope = Factory.Services.CreateScope();
        return await action(scope.ServiceProvider.GetRequiredService<GuardianDbContext>());
    }

    protected static float[] Vector(int length = EmbeddingValidator.Dimension, float seed = 0.1f) =>
        Enumerable.Range(0, length).Select(i => MathF.Sin(seed + i)).ToArray();
}
