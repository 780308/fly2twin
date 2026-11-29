const button = document.querySelector('#download');
const status = document.querySelector('#progress');

async function sha256(buffer) {
  const hash = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
}

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + ' HTTP ' + response.status);
  return response;
}

button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    const model = await (await get('model.json')).json();
    const chunks = [];
    for (const [i, part] of model.chunks.entries()) {
      status.textContent = '正在读取分块 ' + (i + 1) + ' / ' + model.chunks.length;
      const bytes = await (await get(part.file)).arrayBuffer();
      if (bytes.byteLength !== part.bytes || await sha256(bytes) !== part.sha256) {
        throw new Error('分块校验失败 ' + part.file);
      }
      chunks.push(bytes);
    }
    const blob = new Blob(chunks, {type: 'application/octet-stream'});
    chunks.length = 0;
    if (blob.size !== model.bytes || await sha256(await blob.arrayBuffer()) !== model.sha256) {
      throw new Error('完整文件校验失败');
    }
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = model.filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    status.textContent = '校验通过，已开始保存 gaussians.ply。';
  } catch (error) {
    status.textContent = '下载中断。' + error.message + '。点击按钮可以重试。';
  } finally {
    button.disabled = false;
  }
});
