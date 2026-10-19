using Guardian.API.Data;
using Guardian.API.Infrastructure;
using Microsoft.EntityFrameworkCore;
using Scalar.AspNetCore;

namespace Guardian.API
{
    public class Program
    {
        public static void Main(string[] args)
        {
            var builder = WebApplication.CreateBuilder(args);

            // Lokalne sekrety (connection string, klucze podpisu) — plik ignorowany przez git.
            // Testy integracyjne (środowisko Testing) podają własną konfigurację.
            if (!builder.Environment.IsEnvironment("Testing"))
                builder.Configuration.AddJsonFile("appsettings.Local.json", optional: true, reloadOnChange: true);

            builder.Services.AddDbContext<GuardianDbContext>(options => options
                .UseNpgsql(builder.Configuration.GetConnectionString("Guardian"))
                .UseSnakeCaseNamingConvention());

            builder.Services.AddGuardianApi(builder.Configuration);

            var app = builder.Build();

            app.UseExceptionHandler();
            app.UseStatusCodePages();

            if (app.Environment.IsDevelopment())
            {
                app.MapOpenApi();
                app.MapScalarApiReference();
            }

            app.UseHttpsRedirection();

            app.UseAuthentication();
            app.UseAuthorization();

            app.MapControllers();
            app.MapHealthChecks("/health");

            app.Run();
        }
    }
}
