# CHANGELOG

<!-- version list -->

## v1.1.1 (2026-12-28)

### Bug Fixes

- A part without an identifier has an empty list of them
  ([`ec7431e`](https://github.com/jhnnsrs/nd2-converter/commit/ec7431ef3263130f21899bd4601b630cd9eb9501))


## v1.1.0 (2026-12-26)

### Build System

- Needs the mikro client 17.2, which keeps a file's header with the file
  ([`9949065`](https://github.com/jhnnsrs/nd2-converter/commit/99490654653385764d7165edc3c3c1f5db81a28c))

### Features

- What the file says of itself is kept with the file
  ([`55a0247`](https://github.com/jhnnsrs/nd2-converter/commit/55a0247a04392fe01e536b947e0ec737efec08b8))

### Refactoring

- The builders of anchor states are gone, nothing used them
  ([`106d527`](https://github.com/jhnnsrs/nd2-converter/commit/106d527dc960b0aa14b7f4ca483ddd749ec7aee4))


## v1.0.0 (2026-12-25)

### Build System

- Need the released mikro 17 and arkitekt 19.10
  ([`8869301`](https://github.com/jhnnsrs/nd2-converter/commit/88693019a025db7e1be6d4a52837a88a6c29d506))

### Chores

- The shared recording helpers know a routine
  ([`9937dff`](https://github.com/jhnnsrs/nd2-converter/commit/9937dff463728ba0f8072b9c1ac2a25245d9462a))

- The shared recording helpers know what was stated
  ([`c12ffad`](https://github.com/jhnnsrs/nd2-converter/commit/c12ffad1643868ab1982549c7beb581a0b7372e8))

### Features

- A dataset is recorded with one instrument, whatever goes through it
  ([`8597e25`](https://github.com/jhnnsrs/nd2-converter/commit/8597e25d6838c3ce0385918a9ee5d2b9f1956d56))

- An image says once what it was recorded with, and how
  ([`dc38bcf`](https://github.com/jhnnsrs/nd2-converter/commit/dc38bcfe8beb44800ebac2377cf214a1ed37ec1a))

- The recording has what NIS says beside the light and the slots
  ([`a5b665a`](https://github.com/jhnnsrs/nd2-converter/commit/a5b665a2a4c365fe9ae21afd63c728554fb302b4))

- What the makers' data sheets say of a part fills what the file leaves open
  ([`a1d2951`](https://github.com/jhnnsrs/nd2-converter/commit/a1d29512c1c0a6200a81823b5616b7e8109e9481))

- **recording**: Averaged and integrated lines say which they were
  ([`6725e54`](https://github.com/jhnnsrs/nd2-converter/commit/6725e54d47172abe586d274da06f9aefbbc5bf65))

### Testing

- The micro sign kanne writes
  ([`42a7f5c`](https://github.com/jhnnsrs/nd2-converter/commit/42a7f5c41e269f97392507dff4fbf0019a57ce0f))

- The shared harness takes derived datasets
  ([`07082cd`](https://github.com/jhnnsrs/nd2-converter/commit/07082cd09103ba9d85d654569c4703ed6353715f))


## v0.2.0 (2026-12-22)

### Bug Fixes

- Colour images are red, green, blue; and what is sent is held against Bio-Formats
  ([`cdd8ff1`](https://github.com/jhnnsrs/nd2-converter/commit/cdd8ff15f7d8bf62138b6d657d6dd26290f887cf))

### Chores

- Lock mikro 16.6
  ([`5d2fe5b`](https://github.com/jhnnsrs/nd2-converter/commit/5d2fe5b1c34ac5ef8e12ac9a05d4791240d7f341))

### Features

- State what the light of a channel went through
  ([`5937b04`](https://github.com/jhnnsrs/nd2-converter/commit/5937b0446f1c0169db3fed97794b3b66d89f2ed8))


## v0.1.8 (2026-12-18)

### Bug Fixes

- A channel's light path is the state of a content-stored instrument, on arkitekt 19.9, rekuest 19.7
  and mikro 16.2
  ([`c1d5707`](https://github.com/jhnnsrs/nd2-converter/commit/c1d57075554807de00a00a345bd0095fc32be501))


## v0.1.7 (2026-11-25)

### Bug Fixes

- Runs on arkitekt 19
  ([`e0bcbd6`](https://github.com/jhnnsrs/nd2-converter/commit/e0bcbd6e1b33287c54d78ead4f44c6293dc56639))


## v0.1.6 (2026-11-24)

### Bug Fixes

- Build on arkitekt 18.5.2, rekuest 18, arkitekt-spec 13 and mikro 14.2
  ([`a3def65`](https://github.com/jhnnsrs/nd2-converter/commit/a3def6510355df09fdd2a464438d754f7728a891))


## v0.1.5 (2026-11-16)

### Bug Fixes

- Bloks are self-contained <Blok kind context> trees
  ([`c1177f6`](https://github.com/jhnnsrs/nd2-converter/commit/c1177f6873a518c18fef613fd2eb9e8693e9f42d))

### Build System

- Lock arkitekt 18
  ([`714602b`](https://github.com/jhnnsrs/nd2-converter/commit/714602bc64d370e8871596a0fbbd56b69fd2e5d2))


## v0.1.4 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 17 and arkitekt-spec 11
  ([`a7e8c05`](https://github.com/jhnnsrs/nd2-converter/commit/a7e8c05784765b2db28f436236ca1b1f68a9af27))


## v0.1.3 (2026-11-15)

### Bug Fixes

- **deps**: Rekuest 15.0.1 and arkitekt-runtime 10.0.1
  ([`36284f4`](https://github.com/jhnnsrs/nd2-converter/commit/36284f403eb857774ee775fd0ac12edd7e08efc7))


## v0.1.2 (2026-11-15)

### Bug Fixes

- Release an image built on arkitekt 16
  ([`42a6a37`](https://github.com/jhnnsrs/nd2-converter/commit/42a6a37ab9cc77112c7c559b32c0efe87efafee5))


## v0.1.1 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 16, on agent protocol 2
  ([`f7141bf`](https://github.com/jhnnsrs/nd2-converter/commit/f7141bf3b679d6610788436845ef90f931be266a))


## v0.1.0 (2026-11-10)

### Features

- The File port requires an .nd2, on arkitekt 14.1.0 and mikro 13.1
  ([`0abcea2`](https://github.com/jhnnsrs/nd2-converter/commit/0abcea263e70f02cac5ce08d1f23ba8ab068252c))


## v0.0.0 (2026-11-04)

- Initial Release
