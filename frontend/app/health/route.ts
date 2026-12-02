export const dynamic = "force-dynamic";
export const runtime = "nodejs";

function resolveBackendBase(): string {
  const target =
    process.env.AGRODOCK_API_TARGET ||
        "http://127.0.0.1:8196";
  return target.replace(/\/+$/, "");
}

export async function GET(): Promise<Response> {
  try {
    const upstream = await fetch(`${resolveBackendBase()}/health`, {
      cache: "no-store",
    });
    const contentType = upstream.headers.get("content-type") || "application/json";
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": contentType, "cache-control": "no-store" },
    });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    return Response.json(
      { status: "unhealthy", detail: `AgroDock backend unreachable (${resolveBackendBase()}): ${detail}` },
      { status: 502 },
    );
  }
}
