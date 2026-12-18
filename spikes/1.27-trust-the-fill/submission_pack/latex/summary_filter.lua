-- Pandoc Lua filter for Challenge 1.27 ("Trust the Fill") 2-page LaTeX summary.
-- Keeps SUMMARY_2PAGE.md as the single text source; all layout, float placement,
-- widths, cross-references, table alignment, and reference list formatting live here.

local stringify = pandoc.utils.stringify

-- Per-figure layout settings (keyed by basename substring)
-- Note: trim values only remove outer pure-white PNG padding (leaving >=4pt buffer)
-- so microscopy panels remain centered and legible without editing figure files.
local FIG_LAYOUT = {
  fig1_system_diagram_127      = { opts = "width=\\textwidth,trim=2pt 2pt 4pt 2pt,clip", pos = "!ht", label = "fig:1" },
  fig2_side_by_side_127        = { opts = "width=\\textwidth", pos = "!ht", label = "fig:2" },
  fig3_headline_comparison_127 = { opts = "width=\\textwidth", pos = "!ht", label = "fig:3" },
}

-- Render a list of Pandoc Inlines to LaTeX via pandoc.write
local function inlines_to_latex(inlines)
  local doc = pandoc.Pandoc({ pandoc.Plain(inlines) })
  local out = pandoc.write(doc, "latex")
  return (out:gsub("^%s+", ""):gsub("%s+$", ""))
end

-- Convert plain Figure N / Table N mentions in body paragraphs to live LaTeX \ref links
local function link_refs_in_inlines(inlines)
  local out = pandoc.List()
  local i = 1
  while i <= #inlines do
    local cur = inlines[i]
    local nxt = inlines[i + 1]
    local nxt2 = inlines[i + 2]

    -- Match e.g. "(Figure", Space, "1)" or "Figure", Space, "1" or "(Table", Space, "1,"
    if cur and cur.t == "Str" and nxt and nxt.t == "Space" and nxt2 and nxt2.t == "Str" then
      local prefix, kind = cur.text:match("^([%(%[]?)(Figure)$")
      local label_prefix = "fig:"
      if not kind then
        prefix, kind = cur.text:match("^([%(%[]?)(Table)$")
        label_prefix = "tab:"
      end
      if kind then
        local num, suffix = nxt2.text:match("^(%d+)([%)%]%.,;:]*)$")
        if num then
          if prefix ~= "" then
            out:insert(pandoc.Str(prefix))
          end
          out:insert(pandoc.RawInline("latex", kind .. "~\\ref{" .. label_prefix .. num .. "}"))
          if suffix ~= "" then
            out:insert(pandoc.Str(suffix))
          end
          i = i + 3
          goto continue
        end
      end
    end

    out:insert(cur)
    i = i + 1
    ::continue::
  end
  return out
end

-- Strip leading Strong("Figure N.") or Strong("Table N.") + following Space from inlines
local function strip_leading_label(inlines, kind)
  if #inlines >= 1 and inlines[1].t == "Strong" then
    local txt = stringify(inlines[1])
    local num = txt:match("^" .. kind .. "%s+(%d+)%.?$")
    if num then
      local rest = pandoc.List()
      local start_idx = 2
      if #inlines >= 2 and (inlines[2].t == "Space" or inlines[2].t == "SoftBreak") then
        start_idx = 3
      end
      for j = start_idx, #inlines do
        rest:insert(inlines[j])
      end
      return num, rest
    end
  end
  return nil, inlines
end

-- Extract cell inlines from a Pandoc Table Cell
local function cell_inlines(cell)
  local res = pandoc.List()
  for idx, blk in ipairs(cell.contents) do
    if blk.t == "Plain" or blk.t == "Para" then
      if idx > 1 then
        res:insert(pandoc.Space())
      end
      for _, inl in ipairs(blk.content) do
        res:insert(inl)
      end
    end
  end
  return res
end

-- Detect if a table cell is entirely Strong(...) so we can format bold inside siunitx S columns
local function unwrap_bold_cell(inlines)
  if #inlines == 1 and inlines[1].t == "Strong" then
    return true, inlines[1].content
  end
  return false, inlines
end

-- Build a clean publication-grade LaTeX booktabs + siunitx table float
local function render_table_float(caption_inlines, tbl_num, tbl)
  local caption_tex = inlines_to_latex(caption_inlines)
  local lines = {}
  table.insert(lines, "\\begin{table}[!ht]")
  table.insert(lines, "\\centering")
  table.insert(lines, "\\caption{" .. caption_tex .. "}")
  table.insert(lines, "\\label{tab:" .. tostring(tbl_num) .. "}")
  table.insert(lines, "\\sffamily\\fontsize{7.7}{8.8}\\selectfont")
  table.insert(lines, "\\setlength{\\tabcolsep}{3.8pt}")
  table.insert(lines, "\\renewcommand{\\arraystretch}{1.03}")

  local ncols = #tbl.colspecs
  local first_hdr = ""
  if #tbl.head.rows >= 1 and #tbl.head.rows[1].cells >= 1 then
    first_hdr = stringify(cell_inlines(tbl.head.rows[1].cells[1]))
  end

  local schema = "generic"
  local colspec
  if ncols == 6 and first_hdr == "Method" then
    schema = "scores6"
    colspec = "@{}>{\\raggedright\\arraybackslash}XS[table-format=2.2]S[table-format=1.4]S[table-format=1.4]S[table-format=1.4]S[table-format=+1.2]@{}"
  elseif ncols == 5 and first_hdr:match("^Comparison") then
    schema = "paired5"
    colspec = "@{}>{\\raggedright\\arraybackslash}XlS[table-format=+1.2]rr@{}"
  elseif ncols == 7 then
    schema = "legacy7"
    colspec = "@{}lS[table-format=2.2]S[table-format=1.4]S[table-format=1.5]S[table-format=1.4]S[table-format=+1.2]>{\\raggedright\\arraybackslash}X@{}"
  else
    local specs = {}
    for _, cs in ipairs(tbl.colspecs) do
      if cs[1] == "AlignRight" then
        table.insert(specs, "r")
      elseif cs[1] == "AlignCenter" then
        table.insert(specs, "c")
      else
        table.insert(specs, "l")
      end
    end
    colspec = "@{}" .. table.concat(specs, "") .. "@{}"
  end

  table.insert(lines, "\\begin{tabularx}{\\textwidth}{" .. colspec .. "}")
  table.insert(lines, "\\toprule")

  -- Header rows
  for _, row in ipairs(tbl.head.rows) do
    local cells = {}
    for ci, cell in ipairs(row.cells) do
      local ctex = inlines_to_latex(cell_inlines(cell))
      local cplain = stringify(cell_inlines(cell))
      local is_s_col = (schema == "scores6" and ci >= 2)
        or (schema == "paired5" and ci == 3)
        or (schema == "legacy7" and ci >= 2 and ci <= 6)
      if is_s_col then
        if cplain == "90% coverage" then
          table.insert(cells, "{\\shortstack[r]{\\bfseries 90\\%\\\\\\bfseries coverage}}")
        elseif cplain == "Gain vs Kalman-RTS (dB) ↑" then
          table.insert(cells, "{\\shortstack[r]{\\bfseries Gain vs Kalman-RTS\\\\\\bfseries (dB) ↑}}")
        elseif cplain == "PSNR (dB) ↑" then
          table.insert(cells, "{\\shortstack[r]{\\bfseries PSNR\\\\\\bfseries (dB) ↑}}")
        elseif cplain == "PSNR gain (dB) ↑" then
          table.insert(cells, "{\\shortstack[r]{\\bfseries PSNR gain\\\\\\bfseries (dB) ↑}}")
        else
          table.insert(cells, "{\\bfseries " .. ctex .. "}")
        end
      else
        table.insert(cells, "\\textbf{" .. ctex .. "}")
      end
    end
    table.insert(lines, table.concat(cells, " & ") .. " \\\\")
  end
  table.insert(lines, "\\midrule")

  -- Body rows
  local inserted_ext_rule = false
  for _, body in ipairs(tbl.bodies) do
    for ri, row in ipairs(body.body) do
      local row_plain = stringify(cell_inlines(row.cells[1]))
      local col2_plain = (#row.cells >= 2) and stringify(cell_inlines(row.cells[2])) or ""
      local is_ext = row_plain:find("34 ext", 1, true) ~= nil
        or col2_plain:find("34 ext", 1, true) ~= nil
      if is_ext and not inserted_ext_rule then
        table.insert(lines, "\\midrule")
        inserted_ext_rule = true
      end

      local is_headline = row_plain:find("headline", 1, true) ~= nil
        and (schema ~= "paired5" or ri == 1)

      local cells = {}
      for ci, cell in ipairs(row.cells) do
        local inls = cell_inlines(cell)
        local is_bold, inner = unwrap_bold_cell(inls)
        local raw_txt = stringify(inner)
        local is_s_col = (schema == "scores6" and ci >= 2)
          or (schema == "paired5" and ci == 3)
          or (schema == "legacy7" and ci >= 2 and ci <= 6)
        if is_s_col then
          if raw_txt == "n/a" or raw_txt == "—" then
            table.insert(cells, "{" .. raw_txt .. "}")
          elseif is_bold then
            table.insert(cells, "\\bfseries " .. inlines_to_latex(inner))
          else
            table.insert(cells, inlines_to_latex(inls))
          end
        else
          table.insert(cells, inlines_to_latex(inls))
        end
      end

      local prefix = is_headline and "\\rowcolor{rowTint}[0pt][0pt]" or ""
      table.insert(lines, prefix .. table.concat(cells, " & ") .. " \\\\")
    end
  end

  table.insert(lines, "\\bottomrule")
  table.insert(lines, "\\end{tabularx}")
  table.insert(lines, "\\end{table}")
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end

-- Render a Pandoc Figure block into a controlled LaTeX figure float
local function render_figure_float(fig, fig_counter)
  -- Find the Image inside fig.content
  local img_src = nil
  pandoc.walk_block(fig, {
    Image = function(img)
      if not img_src then
        img_src = img.src
      end
    end,
  })
  if not img_src then
    return fig
  end

  -- Extract caption inlines
  local cap_inlines = pandoc.List()
  if fig.caption and fig.caption.long then
    for idx, blk in ipairs(fig.caption.long) do
      if blk.t == "Plain" or blk.t == "Para" then
        if idx > 1 then
          cap_inlines:insert(pandoc.Space())
        end
        for _, inl in ipairs(blk.content) do
          cap_inlines:insert(inl)
        end
      end
    end
  end

  local explicit_num, clean_cap = strip_leading_label(cap_inlines, "Figure")
  local num = explicit_num or tostring(fig_counter)

  -- Pick per-figure layout settings
  local opts = "width=0.95\\textwidth"
  local pos = "!ht"
  local label = "fig:" .. num
  for key, cfg in pairs(FIG_LAYOUT) do
    if img_src:find(key, 1, true) then
      opts = cfg.opts
      pos = cfg.pos
      label = cfg.label
      break
    end
  end

  local cap_tex = inlines_to_latex(clean_cap)
  local lines = {
    "\\begin{figure}[" .. pos .. "]",
    "\\centering",
    "\\includegraphics[" .. opts .. "]{" .. img_src .. "}",
    "\\caption{" .. cap_tex .. "}",
    "\\label{" .. label .. "}",
    "\\end{figure}",
  }
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end

-- Split a "**Citations:** a; b; c." paragraph into a formatted author-year reference list
local function render_citations_list(inlines)
  -- Strip leading Strong("Citations:") and Space
  local rest = pandoc.List()
  local start_idx = 2
  if #inlines >= 2 and (inlines[2].t == "Space" or inlines[2].t == "SoftBreak") then
    start_idx = 3
  end
  for j = start_idx, #inlines do
    rest:insert(inlines[j])
  end

  -- Split on Str ending with ";"
  local items = {}
  local cur = pandoc.List()
  for _, inl in ipairs(rest) do
    if inl.t == "Str" and inl.text:sub(-1) == ";" then
      local stem = inl.text:sub(1, -2)
      if stem ~= "" then
        cur:insert(pandoc.Str(stem))
      end
      table.insert(items, cur)
      cur = pandoc.List()
    elseif #cur == 0 and (inl.t == "Space" or inl.t == "SoftBreak") then
      -- skip leading whitespace after semicolon
    else
      cur:insert(inl)
    end
  end
  if #cur > 0 then
    table.insert(items, cur)
  end

  local tex_items = {}
  for _, item_inlines in ipairs(items) do
    table.insert(tex_items, inlines_to_latex(item_inlines))
  end
  local block = "\\begin{reflist}\n" .. table.concat(tex_items, "; ") .. "\n\\end{reflist}"
  return pandoc.RawBlock("latex", block)
end

function Pandoc(doc)
  local new_blocks = pandoc.List()
  local blocks = doc.blocks
  local i = 1
  local fig_counter = 0
  local tab_counter = 0
  local seen_title = false

  while i <= #blocks do
    local b = blocks[i]

    -- 1. Leading DRAFT line -> template variable draft_banner
    if i == 1 and b.t == "Para" and stringify(b):match("^DRAFT") then
      doc.meta.draft_banner = pandoc.MetaInlines(b.content)
      i = i + 1
      goto continue
    end

    -- 2. H1 Title -> template variable title
    if not seen_title and b.t == "Header" and b.level == 1 then
      doc.meta.title = pandoc.MetaInlines(b.content)
      seen_title = true
      i = i + 1
      goto continue
    end

    -- 3. H2 Section headings -> unnumbered \section* (Markdown already has "1. ", "2. ", etc.)
    -- Emit \FloatBarrier before each section so earlier figures never drift past the next section.
    if b.t == "Header" and b.level == 2 then
      local htex = inlines_to_latex(b.content)
      new_blocks:insert(pandoc.RawBlock("latex", "\\FloatBarrier\n\\section*{" .. htex .. "}"))
      i = i + 1
      goto continue
    end

    -- 4. Figure block
    if b.t == "Figure" then
      fig_counter = fig_counter + 1
      new_blocks:insert(render_figure_float(b, fig_counter))
      i = i + 1
      goto continue
    end

    -- 5. Table caption paragraph ("**Table N.** ...") immediately followed by Table block
    if b.t == "Para" and blocks[i + 1] and blocks[i + 1].t == "Table" then
      local explicit_num, clean_cap = strip_leading_label(b.content, "Table")
      if explicit_num then
        tab_counter = tab_counter + 1
        new_blocks:insert(render_table_float(clean_cap, explicit_num, blocks[i + 1]))
        i = i + 2
        goto continue
      end
    end

    -- 6. Citations paragraph ("**Citations:** ...") -> compact author-year reference list
    if b.t == "Para" and #b.content >= 1 and b.content[1].t == "Strong"
       and stringify(b.content[1]):match("^Citations:?$") then
      new_blocks:insert(render_citations_list(b.content))
      i = i + 1
      goto continue
    end

    -- 7. Normal paragraph: link Figure N / Table N mentions to \ref{fig:N} / \ref{tab:N}
    if b.t == "Para" then
      new_blocks:insert(pandoc.Para(link_refs_in_inlines(b.content)))
      i = i + 1
      goto continue
    end

    new_blocks:insert(b)
    i = i + 1
    ::continue::
  end

  doc.blocks = new_blocks
  return doc
end
