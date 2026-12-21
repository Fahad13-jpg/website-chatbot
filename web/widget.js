// Add the chatbot to any website:
// <script src="https://YOUR-SERVER/widget.js" data-site="https://your-website.com" data-color="#0f4c55"></script>
(() => {
  const me = document.currentScript, server = new URL(me.src).origin;
  const color = /^#[0-9a-f]{6}$/i.test(me.dataset.color || "") ? me.dataset.color : "#5b1647";
  const chat = document.createElement("iframe"), open = document.createElement("button");
  const small = matchMedia("(max-width: 520px)");
  chat.title = "Chat with us";
  chat.hidden = true;
  const place = () => {
    chat.style.cssText = `position:fixed;z-index:2147483000;border:0;background:#fff;box-shadow:0 18px 50px rgb(0 0 0/.3);display:${chat.hidden ? "none" : "block"};` +
      (small.matches ? "inset:0 0 84px 0;width:100%;height:calc(100% - 84px)" : "right:20px;bottom:96px;width:384px;height:min(600px,calc(100vh - 116px));border-radius:18px");
  };
  open.type = "button";
  open.style.cssText = `position:fixed;z-index:2147483001;right:20px;bottom:20px;height:60px;padding:0 24px;border:0;border-radius:30px;background:${color};color:#fff;font:700 17px system-ui,sans-serif;cursor:pointer;box-shadow:0 8px 24px rgb(0 0 0/.3)`;
  const label = () => { open.textContent = chat.hidden ? "Chat with us" : "Close chat"; open.setAttribute("aria-expanded", !chat.hidden); };
  open.onclick = () => {
    chat.src ||= `${server}/chat?site=${encodeURIComponent(me.dataset.site)}&color=${encodeURIComponent(color)}`; // loaded only when wanted
    chat.hidden = !chat.hidden;
    place(); label();
  };
  small.addEventListener("change", place);
  place(); label();
  document.body.append(chat, open);
})();
