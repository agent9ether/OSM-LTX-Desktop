/**
 * OSM: the Ingredients tab of a project. Reusable characters, props, wardrobe, locations, vehicles and
 * styles, each with reference images, a prompt snippet, tags, notes, saved versions and the scenes that
 * use it. Linked scenes get the snippet in their prompt and can start from the ingredient's main image.
 */
import { useEffect, useMemo, useState } from 'react'
import { Car, History, ImagePlus, Layers, MapPin, Package, Palette, Plus, Shirt, Star, Trash2, User, X } from 'lucide-react'

import { Badge } from '@/ds/Badge/Badge'
import { Button } from '@/ds/Button/Button'
import { useProjects } from '../../contexts/ProjectContext'
import { addVisualAssetToProject } from '../../lib/asset-copy'
import { pathToFileUrl } from '../../lib/file-url'
import { readProject } from '../../lib/project-storage'
import {
  ingredientTypeValues,
  type Ingredient,
  type IngredientImage,
  type IngredientType,
  type Project,
} from '../../types/project-model'
import {
  INGREDIENT_SECTION_LABEL,
  INGREDIENT_TYPE_LABEL,
  addIngredient,
  addIngredientImages,
  createIngredient,
  deleteIngredient,
  ingredientUsage,
  linkIngredient,
  mainImage,
  removeIngredientImage,
  restoreIngredientVersion,
  saveIngredientVersion,
  setMainImage,
  unlinkIngredient,
  updateIngredient,
  type IngredientEdit,
} from './ingredients-model'
import styles from './Ingredients.module.scss'

const TYPE_ICON: Record<IngredientType, typeof User> = {
  character: User,
  prop: Package,
  wardrobe: Shirt,
  location: MapPin,
  vehicle: Car,
  style: Palette,
}

type SortKey = 'updated' | 'name'

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** A text field that saves when it loses focus. */
function BlurField({ label, value, multiline = false, placeholder, rows = 3, onSave }: {
  label: string
  value: string
  multiline?: boolean
  placeholder?: string
  rows?: number
  onSave: (value: string) => void
}) {
  const [draft, setDraft] = useState(value)
  useEffect(() => setDraft(value), [value])
  const commit = () => { if (draft !== value) onSave(draft) }
  return (
    <label className={styles.field}>
      <span className={styles.fieldLabel}>{label}</span>
      {multiline ? (
        <textarea className={styles.textarea} rows={rows} value={draft} placeholder={placeholder}
          onChange={(event) => setDraft(event.target.value)} onBlur={commit} />
      ) : (
        <input className={styles.input} value={draft} placeholder={placeholder}
          onChange={(event) => setDraft(event.target.value)} onBlur={commit}
          onKeyDown={(event) => { if (event.key === 'Enter') (event.target as HTMLInputElement).blur() }} />
      )}
    </label>
  )
}

function Collage({ ingredient }: { ingredient: Ingredient }) {
  const main = mainImage(ingredient)
  const others = ingredient.images.filter((image) => image !== main).slice(0, 4)
  if (!main) {
    const Icon = TYPE_ICON[ingredient.type]
    return <div className={styles.collageEmpty}><Icon size={28} /><span>No images yet</span></div>
  }
  return (
    <div className={others.length ? styles.collage : styles.collageSingle}>
      <img className={styles.collageMain} src={pathToFileUrl(main.bigThumbnailPath ?? main.path)} alt="" />
      {others.length ? (
        // One extra image fills the side; two stack; three or four make a 2x2 grid.
        <div className={styles.collageSide} style={{ gridTemplateColumns: others.length > 2 ? '1fr 1fr' : '1fr' }}>
          {others.map((image) => <img key={image.path} src={pathToFileUrl(image.smallThumbnailPath ?? image.path)} alt="" />)}
        </div>
      ) : null}
    </div>
  )
}

export function Ingredients({ project }: { project: Project }) {
  const { setProject } = useProjects()
  const [selectedId, setSelectedId] = useState<string | null>(project.ingredients[0]?.id ?? null)
  const [typeFilter, setTypeFilter] = useState<IngredientType | 'all'>('all')
  const [tagFilter, setTagFilter] = useState<string>('')
  const [sceneFilter, setSceneFilter] = useState<string>('')
  const [sort, setSort] = useState<SortKey>('updated')
  const [message, setMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [versionNote, setVersionNote] = useState('')
  const [tagDraft, setTagDraft] = useState('')

  const selected = project.ingredients.find((ingredient) => ingredient.id === selectedId) ?? null

  const edit = (change: (latest: Project) => Project) => {
    try {
      setProject(project.id, change(readProject(project.id) ?? project))
      setMessage(null)
    } catch (error) {
      setMessage(errorText(error))
    }
  }
  const editIngredient = (ingredientId: string, ingredientEdit: IngredientEdit) =>
    edit((latest) => updateIngredient(latest, ingredientId, ingredientEdit))

  const allTags = useMemo(() => [...new Set(project.ingredients.flatMap((ingredient) => ingredient.tags))].sort(), [project.ingredients])

  const visible = project.ingredients
    .filter((ingredient) => typeFilter === 'all' || ingredient.type === typeFilter)
    .filter((ingredient) => !tagFilter || ingredient.tags.includes(tagFilter))
    .filter((ingredient) => !sceneFilter || ingredientUsage(project, ingredient.id).some(({ scene }) => scene.id === sceneFilter))
    .sort((a, b) => (sort === 'name' ? a.name.localeCompare(b.name) : b.updatedAt - a.updatedAt))

  const addNew = (type: IngredientType) => {
    const ingredient = createIngredient({ type, name: `New ${INGREDIENT_TYPE_LABEL[type].toLowerCase()}` })
    edit((latest) => addIngredient(latest, ingredient))
    setSelectedId(ingredient.id)
  }

  const addImages = async (ingredientId: string) => {
    const paths = await window.electronAPI.showOpenFileDialog({
      title: 'Add reference images',
      filters: [{ name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp'] }],
      properties: ['openFile', 'multiSelections'],
    })
    if (!paths?.length) return
    setBusy(true)
    const images: IngredientImage[] = []
    const failed: string[] = []
    for (const path of paths) {
      const copied = await addVisualAssetToProject(path, project.id, 'image')
      if (copied) images.push({ ...copied, createdAt: Date.now() })
      else failed.push(path.split(/[\\/]/).pop() ?? path)
    }
    setBusy(false)
    if (images.length) edit((latest) => addIngredientImages(latest, ingredientId, images))
    if (failed.length) setMessage(`Could not add: ${failed.join(', ')}`)
  }

  const sections = (typeFilter === 'all' ? ingredientTypeValues : [typeFilter]).map((type) => ({
    type,
    items: visible.filter((ingredient) => ingredient.type === type),
  }))
  const filtering = Boolean(tagFilter || sceneFilter)

  return (
    <div className={styles.root}>
      <div className={styles.main}>
        <header className={styles.header}>
          <Layers className={styles.headerIcon} />
          <div className={styles.headerText}>
            <h2>Ingredients</h2>
            <p>
              Reusable characters, props, wardrobe, locations, vehicles and styles. Link them to scenes in the
              Storyboard: their prompt snippets go into the scene's prompt, and a scene can start from one's main image.
            </p>
          </div>
        </header>

        <div className={styles.toolbar}>
          <select className={styles.select} value={typeFilter} aria-label="Type" onChange={(event) => setTypeFilter(event.target.value as IngredientType | 'all')}>
            <option value="all">All Types</option>
            {ingredientTypeValues.map((type) => <option key={type} value={type}>{INGREDIENT_SECTION_LABEL[type]}</option>)}
          </select>
          <select className={styles.select} value={tagFilter} aria-label="Tag" onChange={(event) => setTagFilter(event.target.value)}>
            <option value="">All Tags</option>
            {allTags.map((tag) => <option key={tag} value={tag}>{tag}</option>)}
          </select>
          <select className={styles.select} value={sceneFilter} aria-label="Linked scene" onChange={(event) => setSceneFilter(event.target.value)}>
            <option value="">All Linked Scenes</option>
            {project.scenes.map((scene, index) => <option key={scene.id} value={scene.id}>Scene {index + 1} · {scene.title}</option>)}
          </select>
          <span className={styles.spacer} />
          <label className={styles.sortLabel}>Sort
            <select className={styles.select} value={sort} onChange={(event) => setSort(event.target.value as SortKey)}>
              <option value="updated">Recently Updated</option>
              <option value="name">Name</option>
            </select>
          </label>
        </div>
        {message ? <p className={styles.message}>{message}</p> : null}

        <div className={styles.sections}>
          {sections.filter((section) => !filtering || section.items.length).map(({ type, items }) => {
            const Icon = TYPE_ICON[type]
            return (
              <section key={type} className={styles.section}>
                <div className={styles.sectionHeader}>
                  <Icon size={18} className={styles.sectionIcon} />
                  <h3>{INGREDIENT_SECTION_LABEL[type]}</h3>
                  <span className={styles.sectionCount}>({items.length})</span>
                  <span className={styles.spacer} />
                  <Button appearance="neutral" hierarchy="secondary" size="sm" label={`Add ${INGREDIENT_TYPE_LABEL[type]}`} leftIcon={<Plus size={14} />} onClick={() => addNew(type)} />
                </div>
                {items.length === 0 ? <p className={styles.muted}>None yet.</p> : (
                  <div className={styles.cards}>
                    {items.map((ingredient) => {
                      const usage = ingredientUsage(project, ingredient.id).length
                      return (
                        <div key={ingredient.id} role="button" tabIndex={0}
                          className={ingredient.id === selectedId ? styles.cardSelected : styles.card}
                          onClick={() => setSelectedId(ingredient.id)}
                          onKeyDown={(event) => { if (event.key === 'Enter') setSelectedId(ingredient.id) }}
                          data-testid="ingredient-card">
                          <Collage ingredient={ingredient} />
                          <div className={styles.cardBody}>
                            <span className={styles.cardTitle}>{ingredient.name}</span>
                            <Badge appearance="brandSecondary" size="xs" text={INGREDIENT_TYPE_LABEL[ingredient.type]} />
                            <p className={styles.cardText}>{ingredient.description || ingredient.promptSnippet || '—'}</p>
                            <div className={styles.cardFoot}>
                              <div className={styles.tags}>{ingredient.tags.slice(0, 4).map((tag) => <span key={tag} className={styles.tag}>{tag}</span>)}</div>
                              <span className={styles.meta}>{usage} scene{usage === 1 ? '' : 's'}</span>
                              <span className={styles.meta}>{ingredient.strength.toFixed(2)}</span>
                            </div>
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </section>
            )
          })}
        </div>
      </div>

      {selected ? (
        <aside className={styles.panel} aria-label="Ingredient details">
          <div className={styles.panelHeader}>
            {mainImage(selected) ? <img src={pathToFileUrl(mainImage(selected)?.smallThumbnailPath ?? mainImage(selected)?.path ?? '')} alt="" /> : <span className={styles.panelThumb} />}
            <div>
              <h3>{selected.name}</h3>
              <Badge appearance="brandSecondary" size="xs" text={INGREDIENT_TYPE_LABEL[selected.type]} />
            </div>
            <button type="button" className={styles.iconButton} aria-label="Close details" onClick={() => setSelectedId(null)}><X size={16} /></button>
          </div>

          <BlurField label="Name" value={selected.name} onSave={(name) => editIngredient(selected.id, { name })} />
          <label className={styles.field}>
            <span className={styles.fieldLabel}>Type</span>
            <select className={styles.select} value={selected.type} onChange={(event) => editIngredient(selected.id, { type: event.target.value as IngredientType })}>
              {ingredientTypeValues.map((type) => <option key={type} value={type}>{INGREDIENT_TYPE_LABEL[type]}</option>)}
            </select>
          </label>
          <BlurField label="Description" multiline value={selected.description} placeholder="Who or what this is, for people." onSave={(description) => editIngredient(selected.id, { description })} />

          <div className={styles.field}>
            <span className={styles.fieldLabel}>Tags</span>
            <div className={styles.tags}>
              {selected.tags.map((tag) => (
                <span key={tag} className={styles.tag}>{tag}
                  <button type="button" aria-label={`Remove tag ${tag}`} onClick={() => editIngredient(selected.id, { tags: selected.tags.filter((other) => other !== tag) })}><X size={10} /></button>
                </span>
              ))}
            </div>
            <input className={styles.input} value={tagDraft} placeholder="Add tags, separated by commas"
              onChange={(event) => setTagDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== 'Enter' || !tagDraft.trim()) return
                editIngredient(selected.id, { tags: [...selected.tags, ...tagDraft.split(',')] })
                setTagDraft('')
              }} />
          </div>

          <label className={styles.field}>
            <span className={styles.fieldLabel}>LoRA strength · {selected.strength.toFixed(2)}</span>
            <input type="range" min={0} max={2} step={0.05} value={selected.strength}
              onChange={(event) => editIngredient(selected.id, { strength: Number(event.target.value) })} />
            <span className={styles.hint}>How strongly the Ingredients LoRA holds this look when a scene uses its image (1.35 is the tuned default). A scene uses the highest strength among its ingredients.</span>
          </label>
          <BlurField label="Prompt snippet" multiline rows={4} value={selected.promptSnippet}
            placeholder="a young athletic man, short brown wavy hair, outdoor travel jacket, backpack"
            onSave={(promptSnippet) => editIngredient(selected.id, { promptSnippet })} />
          <BlurField label="Notes" multiline value={selected.notes} placeholder="Keep facial features consistent across scenes." onSave={(notes) => editIngredient(selected.id, { notes })} />

          <div className={styles.field}>
            <span className={styles.fieldLabel}>Reference images ({selected.images.length})</span>
            <div className={styles.imageGrid}>
              {selected.images.map((image, index) => (
                <div key={`${image.path}-${index}`} className={index === selected.mainImageIndex ? styles.imageMain : styles.image}>
                  <img src={pathToFileUrl(image.smallThumbnailPath ?? image.path)} alt="" />
                  <div className={styles.imageActions}>
                    <button type="button" aria-label="Use as main image" title="Use as main image" onClick={() => edit((latest) => setMainImage(latest, selected.id, index))}><Star size={12} /></button>
                    <button type="button" aria-label="Remove image" title="Remove image" onClick={() => edit((latest) => removeIngredientImage(latest, selected.id, index))}><Trash2 size={12} /></button>
                  </div>
                </div>
              ))}
              <button type="button" className={styles.addImage} disabled={busy} onClick={() => void addImages(selected.id)}>
                <ImagePlus size={18} /><span>{busy ? 'Adding…' : 'Add images'}</span>
              </button>
            </div>
          </div>

          <div className={styles.field}>
            <span className={styles.fieldLabel}><History size={12} /> Version history ({selected.versions.length})</span>
            <div className={styles.row}>
              <input className={styles.input} value={versionNote} placeholder="What changed, e.g. refined face"
                onChange={(event) => setVersionNote(event.target.value)} />
              <Button appearance="neutral" hierarchy="secondary" size="sm" label="Save version"
                onClick={() => { edit((latest) => saveIngredientVersion(latest, selected.id, versionNote)); setVersionNote('') }} />
            </div>
            {[...selected.versions].reverse().map((version) => (
              <div key={version.number} className={styles.version}>
                <span className={styles.versionNumber}>v{version.number}</span>
                <span className={styles.versionText}>{version.note}<small>{new Date(version.createdAt).toLocaleString()}</small></span>
                <button type="button" className={styles.linkButton} onClick={() => {
                  if (window.confirm(`Restore v${version.number}? The current description, snippet and images are replaced (save a version first to keep them).`)) {
                    edit((latest) => restoreIngredientVersion(latest, selected.id, version.number))
                  }
                }}>Restore</button>
              </div>
            ))}
          </div>

          <div className={styles.field}>
            <span className={styles.fieldLabel}>Usage across scenes ({ingredientUsage(project, selected.id).length})</span>
            {ingredientUsage(project, selected.id).map(({ scene, number }) => (
              <div key={scene.id} className={styles.usage}>
                <span>Scene {number} · {scene.title}{scene.startFrameIngredientId === selected.id ? ' · start frame' : ''}</span>
                <button type="button" className={styles.iconButton} aria-label={`Unlink from scene ${number}`} onClick={() => edit((latest) => unlinkIngredient(latest, scene.id, selected.id))}><X size={14} /></button>
              </div>
            ))}
            {project.scenes.length ? (
              <select className={styles.select} value="" aria-label="Attach to scene"
                onChange={(event) => { if (event.target.value) edit((latest) => linkIngredient(latest, event.target.value, selected.id)) }}>
                <option value="">Attach to scene…</option>
                {project.scenes.map((scene, index) => scene.ingredientIds.includes(selected.id) ? null : (
                  <option key={scene.id} value={scene.id}>Scene {index + 1} · {scene.title}</option>
                ))}
              </select>
            ) : <p className={styles.muted}>Add scenes in the Storyboard to attach this ingredient.</p>}
          </div>

          <div className={styles.panelActions}>
            <Button appearance="danger" hierarchy="secondary" size="sm" label="Delete ingredient" leftIcon={<Trash2 size={14} />}
              onClick={() => {
                if (window.confirm(`Delete "${selected.name}"? It is removed from every scene. Its image files stay in the project folder.`)) {
                  edit((latest) => deleteIngredient(latest, selected.id))
                  setSelectedId(null)
                }
              }} />
          </div>
        </aside>
      ) : null}
    </div>
  )
}
