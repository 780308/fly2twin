// Render the repository's authored diagrams locally. No Mermaid JS is shipped to readers.
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright-core");

async function render(folder) {
  const pieces = JSON.parse(fs.readFileSync(0, "utf8"));
  const modules = process.env.MER;
  const files = fs.readdirSync(modules).filter(f => /^mermaid\.core[-.].*js$/.test(f));
  if (files.length !== 1) throw Error("Set MER to the installed Mermaid ES module directory");
  const browser = await chromium.launch({executablePath: process.env.CHROME,
    args: ["--disable-gpu", "--disable-background-networking"]});
  try {
    const page = await browser.newPage();
    await page.route("**/*", route => {
      const u = new URL(route.request().url());
      if (u.hostname !== "local.invalid") return route.abort();
      const name = u.pathname.slice(1);
      if (!name) return route.fulfill({contentType:"text/html", body:"<html lang=zh-CN><body></body></html>"});
      if (!/^[a-zA-Z0-9_.-]+\.js$/.test(name)) return route.abort();
      return route.fulfill({contentType:"text/javascript", path:path.join(modules,name)});
    });
    await page.goto("https://local.invalid/");
    await page.evaluate(async file => {
      window.graph = (await import("/" + file)).default;
      window.graph.initialize({startOnLoad:false, securityLevel:"strict", theme:"base",
        fontFamily:"Noto Sans CJK SC, Microsoft YaHei, sans-serif", deterministicIds:true,
        deterministicIDSeed:"fly2twin13", themeVariables:{
          primaryColor:"#e2f4ee", primaryBorderColor:"#247269", primaryTextColor:"#172c32",
          secondaryColor:"#e3edfa", tertiaryColor:"#fff2d2", lineColor:"#325363", fontSize:"16px",
          background:"#ffffff", edgeLabelBackground:"#ffffff"
        }});
    }, files[0]);
    for (const [key, text] of Object.entries(pieces)) {
      if (!/^flow_\d+$/.test(key)) throw Error("Invalid diagram ID");
      const svg = await page.evaluate(async args =>
        (await window.graph.render(args.key, args.text)).svg, {key,text});
      if (!svg.startsWith("<svg") || svg.includes("<script")) throw Error("Invalid graphic");
      fs.writeFileSync(path.join(folder, key+".svg"), svg);
    }
  } finally {
    await browser.close();
  }
}
render(process.argv[2]).catch(e => {console.error(e);process.exitCode=1;});
