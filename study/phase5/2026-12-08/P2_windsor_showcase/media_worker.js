// R2 serves immutable, checksum-pinned research artifacts. The generated table lists only Windsor outputs.
const assets = /* ASSET_INDEX */ {};
const chunkBytes = 8 * 1024 * 1024;
const showcase = "https://780308.github.io/fly2twin/showcase/windsor/";
const cors = {"Access-Control-Allow-Origin":"*", "Access-Control-Expose-Headers":"Accept-Ranges, Content-Length, Content-Range, ETag"};
const respond = (body, status=200, headers={}) => new Response(body,{status, headers:{...cors,...headers}});
const key = (a, i) => "windsor/" + a.sha256 + "/" + i;

function requestedRange(range, size) {
  if (!range) return [0,size-1];
  const match = /^bytes=(\d*)-(\d*)$/.exec(range);
  if (!match || (!match[1] && !match[2])) return null;
  const first = match[1] ? Number(match[1]) : Math.max(0,size-Number(match[2]));
  const last = match[1] && match[2] ? Math.min(size-1,Number(match[2])) : size-1;
  return Number.isSafeInteger(first) && Number.isSafeInteger(last) && first<=last && first<size ? [first,last] : null;
}

async function readAsset(request, bucket, name, asset) {
  if (!await bucket.head(key(asset,"ready"))) return respond("Asset awaiting verification",404,{"Cache-Control":"no-store"});
  const range = request.headers.get("Range"), bounds = requestedRange(range,asset.bytes);
  if (!bounds) return respond(null,416,{"Content-Range":"bytes */"+asset.bytes});
  const [first,last] = bounds;
  const headers = {
    "Content-Type":name.endsWith(".mp4")?"video/mp4":"application/octet-stream",
    "Content-Length":String(last-first+1), "Accept-Ranges":"bytes","ETag":'"'+asset.sha256+'"',
    "Cache-Control":"public, max-age=86400, immutable", "X-Content-Type-Options":"nosniff"
  };
  if (range) headers["Content-Range"]="bytes "+first+"-"+last+"/"+asset.bytes;
  if (new URL(request.url).searchParams.has("download")) headers["Content-Disposition"]='attachment; filename="'+name+'"';
  let offset=first;
  const stream = request.method==="HEAD" ? null : new ReadableStream({
    async pull(controller) {
      if (offset>last) { controller.close(); return; }
      const i=Math.floor(offset/chunkBytes), start=offset%chunkBytes;
      const count=Math.min(chunkBytes-start,last-offset+1);
      const part=await bucket.get(key(asset,i),{range:{offset:start,length:count}});
      if (!part) throw new Error("Stored part unavailable");
      controller.enqueue(new Uint8Array(await part.arrayBuffer()));
      offset+=count;
    }
  });
  return respond(stream,range?206:200,headers);
}

export default {
  async fetch(request, env) {
    const url=new URL(request.url);
    if (url.pathname==="/") return Response.redirect(showcase,302);
    const [_,action,name,index]=url.pathname.split("/");
    const asset=Object.hasOwn(assets,name) ? assets[name] : null;
    if (!asset) return respond(null,404);
    if (action==="assets" && ["GET","HEAD"].includes(request.method)) return readAsset(request,env.BUCKET,name,asset);
    if (action!=="ingest" || request.method!=="PUT" || !env.WINDSOR_UPLOAD_KEY ||
        request.headers.get("Authorization")!=="Bearer "+env.WINDSOR_UPLOAD_KEY) return respond(null,404);
    if (index==="complete") {
      const parts=await Promise.all(asset.parts.map((_,i)=>env.BUCKET.head(key(asset,i))));
      if (parts.some(p=>!p)) return respond("Incomplete",409);
      await env.BUCKET.put(key(asset,"ready"),asset.sha256);
      return respond(null,204);
    }
    if (!/^(0|[1-9]\d*)$/.test(index)) return respond(null,404);
    const i=Number(index);
    if (i>=asset.parts.length) return respond(null,404);
    const length=Math.min(chunkBytes,asset.bytes-i*chunkBytes);
    if (Number(request.headers.get("Content-Length"))!==length) return respond("Length mismatch",400);
    const bytes=await request.arrayBuffer();
    const digest=await crypto.subtle.digest("SHA-256",bytes);
    const hex=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,"0")).join("");
    if (hex!==asset.parts[i]) return respond("SHA-256 mismatch",422);
    await env.BUCKET.put(key(asset,i),bytes);
    return respond(null,204);
  }
}
