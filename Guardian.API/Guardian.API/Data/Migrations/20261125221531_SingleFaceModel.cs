using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Guardian.API.Data.Migrations
{
    /// <inheritdoc />
    public partial class SingleFaceModel : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            // Jeden model twarzy (SFace, 128 wymiarów): wektory innych modeli są usuwane. Zdjęcia zostają —
            // przyjęte zdjęcia bez wektorów mają w migawce needsEmbeddings, więc stacja policzy je od nowa.
            migrationBuilder.Sql("DELETE FROM face_embeddings WHERE model <> 'SFace' OR cardinality(vector) <> 128;");
            // Nowa wersja danych twarzy: stacje pobiorą pełną migawkę.
            migrationBuilder.Sql("UPDATE families SET face_data_version = face_data_version + 1;");

            migrationBuilder.DropIndex(
                name: "ix_face_embeddings_sample_id_model_variant",
                table: "face_embeddings");

            migrationBuilder.DropColumn(
                name: "model",
                table: "face_embeddings");

            migrationBuilder.CreateIndex(
                name: "ix_face_embeddings_sample_id_variant",
                table: "face_embeddings",
                columns: new[] { "sample_id", "variant" },
                unique: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "ix_face_embeddings_sample_id_variant",
                table: "face_embeddings");

            migrationBuilder.AddColumn<string>(
                name: "model",
                table: "face_embeddings",
                type: "character varying(64)",
                maxLength: 64,
                nullable: false,
                defaultValue: "SFace");

            migrationBuilder.CreateIndex(
                name: "ix_face_embeddings_sample_id_model_variant",
                table: "face_embeddings",
                columns: new[] { "sample_id", "model", "variant" },
                unique: true);
        }
    }
}
