#let article(
  title: none,
  subtitle: none,
  authors: none,
  date: none,
  institut: none,
  keywords: none,
  confidential: false,
  thesis-type: none,
  degree-type: none,
  study-year: none,
  submission-date: none,
  study-direction: none,
  supervisors: none,
  cover-image: none,
  abstract: none,
  abstract-title: none,
  cols: 1,
  margin: (x: 1.25in, y: 2cm),
  paper: "us-letter",
  lang: "en",
  region: "US",
  font: "Helvetica",
  fontsize: 11pt,
  title-size: 1.5em,
  subtitle-size: 1.25em,
  heading-family: "libertinus serif",
  heading-weight: "bold",
  heading-style: "normal",
  heading-color: black,
  heading-line-height: 0.65em,
  sectionnumbering: none,
  number-depth: none,
  pagenumbering: "1",
  toc: false,
  toc_title: none,
  toc_depth: none,
  toc_indent: 1.5em,
  doc,
) = {
  // 1. Basic Document Settings
  set page(
    paper: paper,
    margin: margin,
    numbering: none, // Title page has no numbers
  )
  set par(leading: 1.0em, justify: true)
  set text(lang: lang, region: region, font: font, size: fontsize)
  
  set heading(
    numbering: if sectionnumbering != none {
      (..nums) => if nums.pos().len() <= number-depth {
        numbering(sectionnumbering, ..nums)
      }
    } else { none }
  )

  show heading: it => {
    it
    v(0.5em)
  }

  // 2. Title Page Logic
  if title != none or authors != none {
    page(numbering: none)[
      #align(center)[
        #if lang == "en" [
          ZURICH UNIVERSITY OF APPLIED SCIENCES \
          DEPARTEMENT LIFE SCIENCES AND FACILITY MANAGEMENT
        ] else [
          ZÜRCHER HOCHSCHULE FÜR ANGEWANDTE WISSENSCHAFTEN \
          DEPARTEMENT LIFE SCIENCES UND FACILITY MANAGEMENT
        ]
        #if institut != none [ \ #upper(institut) ]
      ]
      
      #v(1fr)
      
      #align(center)[#block(inset: 2em)[
        #set par(leading: heading-line-height)
        #text(weight: "bold", size: title-size)[#title]
        
        #if subtitle != none {
          parbreak()
          text(weight: "bold", size: subtitle-size)[#subtitle]
        }
        
        #if cover-image != none {
          v(0.5cm)
          image(cover-image.src, width: eval(cover-image.max-width), height: eval(cover-image.max-height), fit: "contain")
          v(0.1cm)
        }
        
        #if confidential {
          parbreak()
          text(weight: "bold", size: subtitle-size)[#(if lang == "en" { "Confidential" } else { "Vertraulich" })]
        }
        
        #if thesis-type != none {
          v(0.2cm)
          text(weight: "bold", size: subtitle-size)[#thesis-type]
        }
      ]]

      #v(0.5cm)

      #if authors != none {
        align(center)[
          #(if lang == "en" { "by" } else { "von" }) \
          #for author in authors [ #author.name \ ]
          
          #if degree-type != none and study-year != none [ \ #degree-type #study-year ]
          #if submission-date != none [ \ #(if lang == "en" { "Submission date: " } else { "Abgabedatum: " }) #submission-date ]
          #if study-direction != none [ \ #(if lang == "en" { "Study Direction: " } else { "Studiengang: " }) #study-direction ]
        ]
      }

      #v(1fr)
      
      #if supervisors != none {
        align(left)[
          #strong(if lang == "en" { "Supervisors:" } else { "Betreuer / Betreuerinnen:" }) \
          #for supervisor in supervisors [
            #if supervisor.at("title", default: none) != none [#supervisor.title] #supervisor.name \
            #v(0.1em)
          ]
        ]
      }
    ]
  }
  // 3. Post-Title Page (Keywords / Institute Info)
  if keywords != none or institut != none {
    page(numbering: none)[
      #if keywords != none {
        align(left)[
          #strong(if lang == "en" { "Keywords:" } else { "Schlagworte:" }) #keywords
        ]
        v(2em)
      }
      
      #if institut != none {
        align(left)[
          #institut \
          #(if lang == "en" { "Department Life Sciences and Facility Management" } else { "Departement Life Sciences und Facility Management" }) \
          #(if lang == "en" { "Zurich University of Applied Sciences" } else { "Zürcher Hochschule für Angewandte Wissenschaften" })
        ]
      }
    ]
  }

  // 4. Main Content Settings (Headers/Footers)
  set page(
    numbering: pagenumbering,
    header: [
      #text(size: 0.8em)[
        #grid(
          columns: (1fr, 1fr, 1fr),
          align: (left, center, right),
          gutter: 1em,
          [ZHAW LSFM],
          [#if thesis-type != none [#thesis-type]],
          [#if authors != none {
            authors.map(a => a.name).join(", ")
          }]
        )
      ]
      #v(0.3em)
      #line(length: 100%, stroke: 0.5pt)
    ],
    footer: [
      #align(center)[#text(size: 0.8em)[#context counter(page).display()]]
    ]
  )
  counter(page).update(1)

  // 5. Abstract & TOC
  if abstract != none {
    block(inset: 2em)[
      #text(weight: "semibold")[#abstract-title] #h(1em) #abstract
    ]
  }

  if toc {
    let t_title = if toc_title == none { auto } else { toc_title }
    outline(title: t_title, depth: toc_depth, indent: toc_indent)
    v(2em)
  }

  // 6. Body Text
  set par(leading: 1.2em)
  set table(inset: 6pt, stroke: none)

  if cols == 1 {
    doc
  } else {
    columns(cols, doc)
  }
}