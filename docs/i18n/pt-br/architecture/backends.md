# Backends de computação

A VIVA roda na CPU, em Gleam. O Nx/EXLA é um jeito opcional de acelerar os módulos neurais, e nada no repositório depende dele.

Três regras valem em todo lugar:

1. **O backend Pure tem suporte.** Ele é o resultado de referência, não um quebra-galho.
2. **A aceleração é opcional.** A VIVA precisa compilar, rodar e passar nos testes sem ela.
3. **Os backends podem compartilhar lógica, mas nenhum é removido por isso.** Compartilhar código é bom; eliminar `Pure`, `Nx` ou `CUDA` para chegar lá, não.

## As três opções

Elas são definidas em `viva/neural/nx_backend`:

| Backend | Roda em | Status |
|:--|:--|:--|
| `Pure` | CPU, pelo `viva_tensor` | Implementado e testado |
| `Nx` | No dispositivo que o provedor escolher | A ponte está implementada; o provedor não vem incluído |
| `CUDA(gpu_index)` | O mesmo caminho de `Nx` | O mesmo de `Nx`. O índice ainda não é usado |

`Pure` quer dizer sem Nx. O `viva_tensor` tem uma biblioteca nativa própria, também opcional, para operações grandes.

## Quem usa

| Usa um backend | Não usa |
|:--|:--|
| `viva/neural/network_accelerated` | Almas, memória e corpo |
| `viva/neural/conv` | Supervisor e telemetria |
| | Os experimentos em `experiments/` |

Por isso, hoje uma GPU não deixa uma alma mais rápida.

## Escolher um backend

```gleam
import gleam/io
import gleam/string
import viva/neural/nx_backend.{Nx, Pure}
import viva_tensor/tensor

pub fn main() {
  let assert Ok(a) = tensor.matrix(2, 2, [1.0, 2.0, 3.0, 4.0])

  // Sempre na CPU.
  io.println(string.inspect(nx_backend.matmul(a, a, Pure)))

  // No Nx se houver provedor carregado; na CPU se não houver.
  io.println(string.inspect(nx_backend.matmul(a, a, Nx)))

  // O que `Nx` significa de verdade agora.
  io.println(string.inspect(nx_backend.effective_backend(Nx)))
}
```

Sem provedor, os dois produtos são iguais e a última linha é `Pure`.

`network_accelerated.forward` escolhe sozinho: Nx se estiver carregado, Pure se não. `network_accelerated.forward_with_backend` e `conv.forward_with_backend` recebem o backend como argumento.

## Sem provedor

Este é o caso normal. Toda função de `nx_backend` continua respondendo:

| Chamada | Resultado |
|:--|:--|
| Qualquer operação com `Nx` ou `CUDA(_)` | O mesmo de `Pure` |
| `init()`, `cuda_available()` | `False` |
| `default_device()` | `"cpu"` |
| `set_backend("cuda")` | Um aviso no log, e continua na CPU |
| `jit(f)`, `jit2(f)` | `f`, sem mudança |
| `to_gpu(t)` | O tensor continua na memória |

O `test/nx_backend_fallback_test.gleam` confere isso para os três backends.

## Fornecer o Nx

A VIVA não tem código Elixir, então o provedor precisa vir da aplicação que usa a VIVA. Ele é um módulo Elixir chamado `VivaNx`, no code path junto com o Nx. É o EXLA que o faz rodar numa GPU.

- Ele precisa exportar todas as funções de `contract/0` em `src/ffi/viva_nx_check.erl`. Se faltar uma, o provedor inteiro é recusado e a VIVA continua na CPU.
- A verificação roda uma vez e fica em cache. Se o provedor for carregado depois, chame `nx_backend.init()`.

Os testes carregam um provedor falso para provar que a ponte o chama. **Nenhum provedor Nx/EXLA real é testado neste repositório**, então não há velocidade medida para citar, e duas coisas ficam em aberto:

- Com um provedor, os resultados podem diferir de `Pure` nos últimos dígitos.
- `Pure` devolve um `Error` quando os formatos não combinam. Com um provedor, isso depende do provedor.

## Compartilhar lógica entre backends

A lógica comum pode ficar num lugar só, desde que cada backend continue funcionando sozinho.

| Bom compartilhar | Fica em cada backend |
|:--|:--|
| Tipos, como `Backend`, `Activation` e `Tensor` | A aritmética em si |
| Verificações de formato, eixos, padding e stride | Mover dados entre a CPU e o dispositivo |
| Dividir e juntar lotes | Compilação (`jit`) |
| A escolha do backend: `effective_backend` | |
| Casos de teste e resultados esperados | |

Ao adicionar ou mudar uma operação:

1. Escreva primeiro a versão `Pure`. Ela define a resposta certa.
2. Adicione o ramo `Nx | CUDA(_)` atrás de `effective_backend`.
3. Se ela chamar uma função nova do provedor, inclua essa função em `contract/0` também.
4. Teste os três backends em `test/nx_backend_fallback_test.gleam`.

O núcleo fica fora disso: `viva/soul`, `viva/memory` e `viva/embodied/embodiment` não podem importar um backend. O navegador roda o mesmo código.

## O `viva/infra/gpu` é um stub

Ele tem tipos próprios, `CPU`, `GPU` e `ExlaCpu`, para lotes de humores. O lado nativo dele, `viva_gpu_ffi.erl`, não calcula nada:

- `gpu.detect()` sempre responde `CPU`, e esse caminho funciona.
- Passar `GPU` ou `ExlaCpu` na mão dá um resultado errado: os lotes de humor voltam sem mudança, e as funções de matriz devolvem uma lista vazia.

Passe sempre o que `gpu.detect()` devolver.

## Outro código nativo

Estas bibliotecas não são backends Nx. Cada uma é opcional e tem a própria API.

| Biblioteca | Para | Precisa de | Se faltar |
|:--|:--|:--|:--|
| `native/c` | Vetores rápidos para `viva/memory/simd` | AVX2 e FMA | As mesmas funções, em Erlang |
| `native/viva_burn` | Lotes de redes e uma tarefa de física 2D | CUDA por padrão; tem a feature `cpu` | As chamadas falham com `undef` |
| `native/viva_glands` | Vetores holográficos | CUDA por padrão; CPU com `make glands-cpu` | As chamadas falham com `undef` |
| `native/viva_jolt` | Física 3D | Só CPU | As chamadas falham com `undef` |
| `native/viva_llm` | Estados ocultos de um modelo de linguagem | Um modelo GGUF | As chamadas falham com `undef` |

Os testes que precisam de `viva_burn`, `viva_jolt` ou `viva_llm` se pulam quando ela falta. O `site/kernel`, em Rust, é a aritmética da alma para o site público, em WebAssembly. O `native/viva_inheritance` compila o mesmo código como programa para um experimento: `gleam run -- inheritance --engine=native` o executa depois de `make native-inheritance`. Não é um NIF, a BEAM é o padrão e a referência, e a falta do programa é um erro.
