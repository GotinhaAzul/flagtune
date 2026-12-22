<p align="center">
  <img src="docs/hero.jpg" alt="flagtune no computador e no celular: um chat com ferramentas para o dia a dia" width="860">
</p>

<h1 align="center">flagtune</h1>

<p align="center"><a href="README.md">English</a> · <b>Português</b></p>

<p align="center">
  <b>Uma IA privada para o dia a dia, no seu próprio computador.</b><br>
  Converse, traduza, corrija textos, resuma, leia fotos e trabalhe em documentos. No celular também.
</p>

## O que dá para fazer

- **Chat** com histórico que você pode pesquisar, anexos (fotos, PDFs, Word e texto),
  edição de perguntas, novas tentativas e leitura em voz alta.
- **Ferramentas** para as tarefas pequenas: traduzir, corrigir um texto (vendo o que
  mudou), resumir textos longos, escrever uma resposta, explicar algo, ler uma foto.
- **Documentos**: PDFs, Word, planilhas e designs.
- **No celular**: o [app para Android](docs/android.md) roda a IA no próprio celular,
  sem internet. Ou leia um código com a câmera, em qualquer celular, e o flagtune abre
  no navegador com a IA rodando no seu computador. Sem conta e sem nuvem.

O flagtune olha a sua máquina, escolhe o modelo que cabe nela, baixa, encontra os
melhores ajustes do [llama.cpp](https://github.com/ggml-org/llama.cpp) e abre o chat.

## Como instalar

Baixe o app para o seu sistema na
[versão mais recente](https://github.com/GotinhaAzul/flagtune/releases/latest):

| Sistema | Arquivo |
|---|---|
| Windows 10/11 | `flagtune_*_x64-setup.exe` (ou o `.msi`) |
| macOS, Apple Silicon / Intel | `flagtune_*_aarch64.dmg` / `flagtune_*_x64.dmg` |
| Ubuntu, Debian | `flagtune_*_amd64.deb` |
| Fedora, openSUSE | `flagtune-*.x86_64.rpm` |
| Qualquer Linux | `flagtune_*_amd64.AppImage` |

Os instaladores ainda não são assinados: no Windows, escolha *Mais informações →
Executar assim mesmo*; no macOS, clique com o botão direito no app e escolha *Abrir* na
primeira vez.

## Idioma

A interface segue o idioma do aparelho. Para mudar, abra **Ajustes → Idioma**. A linha de
comando e o restante da [documentação](README.md#documentation) estão em inglês.

## Privacidade

As conversas e os arquivos ficam no seu computador. A internet só é usada para baixar
modelos e o llama.cpp e quando você liga **Buscar na web**, que envia apenas aquela
mensagem ao DuckDuckGo. Outros aparelhos precisam ser pareados com um código; na rede
local a conexão não é criptografada, então fora de casa prefira o Tailscale.
