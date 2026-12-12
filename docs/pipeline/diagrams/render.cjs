/* Render the three Mermaid sources using an existing browser and ES module build.
   Arguments: Mermaid core module, Playwright package directory, Chromium binary. */
const fs = require('node:fs/promises');
const path = require('node:path');
const [core, playwright, chromiumPath] = process.argv.slice(2).map(p => path.resolve(p));
const {chromium} = require(playwright);

async function main() {
  console.log('Inputs:', core, playwright, chromiumPath, 'diagram sources and outputs:', __dirname);
  const browser = await chromium.launch({executablePath: chromiumPath,
    args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport: {width:1600,height:1000}});
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.hostname !== 'diagrams.local') return route.abort();
      if (url.pathname === '/') return route.fulfill({contentType:'text/html',body:'<html><meta charset="utf-8"><body></body></html>'});
      if (!/^\/[\w.-]+\.js$/.test(url.pathname)) return route.abort();
      return route.fulfill({contentType:'text/javascript',body:await fs.readFile(path.join(path.dirname(core),url.pathname.slice(1)))});
    });
    await page.goto('http://diagrams.local/');
    for (const file of (await fs.readdir(__dirname)).filter(f => f.endsWith('.mmd')).sort()) {
      const source = await fs.readFile(path.join(__dirname,file), 'utf8');
      const result = await page.evaluate(async ({source, modulePath, id}) => {
        const {default:mermaid} = await import(modulePath);
        mermaid.initialize({startOnLoad:false,securityLevel:'strict',theme:'base',fontFamily:'Noto Sans CJK SC, sans-serif',
          htmlLabels:false,flowchart:{htmlLabels:false,nodeSpacing:26,rankSpacing:34,padding:11,curve:'linear'},
          themeVariables:{primaryColor:'#eef4f8',primaryTextColor:'#152d3d',primaryBorderColor:'#587584',lineColor:'#5b7180',
            clusterBkg:'#f9f7f1',clusterBorder:'#aaa18c',fontSize:'16px'}});
        const result = await mermaid.render(id, source);
        document.body.innerHTML = result.svg;
        const svg = document.querySelector('svg');
        const nodes = [...svg.querySelectorAll('g.node')];
        const edges = [...svg.querySelectorAll('path.flowchart-link')];
        const frame = svg.getBoundingClientRect();
        for (const node of nodes) {
          const b = node.getBoundingClientRect();
          if (b.left < frame.left-1 || b.right > frame.right+1 || b.top < frame.top-1 || b.bottom > frame.bottom+1)
            throw Error('Clipped node ' + node.id);
        }
        if (!nodes.length || !edges.length || edges.some(e => !e.getAttribute('d') || e.getAttribute('d').includes('NaN')))
          throw Error('Missing or invalid diagram geometry');
        const v = svg.viewBox.baseVal;
        svg.setAttribute('width', Math.ceil(v.width));
        svg.setAttribute('height', Math.ceil(v.height));
        svg.removeAttribute('style');
        return {svg:new XMLSerializer().serializeToString(svg),nodes:nodes.length,edges:edges.length,width:v.width,height:v.height};
      }, {source, modulePath:'/'+path.basename(core), id:'f2t'+file.slice(0,2)});
      await fs.writeFile(path.join(__dirname,file.replace('.mmd','.svg')), result.svg);
      console.log(file, result.nodes, 'nodes', result.edges, 'edges', result.width, 'x', result.height);
    }
  } finally {
    await browser.close();
  }
}
main().catch(e => {console.error(e);process.exitCode=1;});
