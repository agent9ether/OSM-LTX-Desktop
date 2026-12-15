/** OSM: which ApiClient call chooses a listed GGUF model for generation. */
export type GgufModelKind = 'transformer' | 'text_encoder'

export function ggufChooseEndpoint(kind: GgufModelKind): 'useGgufTransformer' | 'useGgufTextEncoder' {
  return kind === 'transformer' ? 'useGgufTransformer' : 'useGgufTextEncoder'
}
