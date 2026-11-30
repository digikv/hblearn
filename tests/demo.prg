/* hblearn demo: customers -> groups (k-means), who pays late (tree, forest), a chart (PCA)
   build: hbmk2 demo.prg ../../hbplot/hbplot.hbc   (hbplot next to hblearn) */

PROCEDURE Main()

   LOCAL aNames := { "promet", "racuna", "kasnjenje", "reklamacije", "godina" }
   LOCAL aX := {}, aLate := {}, i, nType, a, o, oS, aZ, aG, r, k, aSer, oChart, nI

   /* 600 customers of three kinds: big, small regular, small careless */
   hb_RandomSeed( 5 )
   FOR i := 1 TO 600
      nType := hb_RandomInt( 1, 3 )
      a := { iif( nType == 1, hb_Random( 400, 900 ), hb_Random( 20, 150 ) ), ;      /* turnover, thousands */
             iif( nType == 1, hb_RandomInt( 40, 120 ), hb_RandomInt( 5, 40 ) ), ;   /* invoices a year */
             iif( nType == 3, hb_Random( 20, 60 ), hb_Random( 0, 15 ) ), ;          /* mean days late */
             hb_RandomInt( 0, iif( nType == 3, 6, 2 ) ), ;                         /* complaints */
             hb_RandomInt( 1, 15 ) }                                                /* years a customer */
      AAdd( aX, a )
      /* late with the next invoice: mostly the careless, sometimes the others */
      AAdd( aLate, iif( a[ 3 ] + a[ 4 ] * 4 + hb_Random( 0, 25 ) > 45, "kasni", "uredno" ) )
   NEXT

   ? "1. Groups of customers (k-means on standardized data)"
   oS := HLScaler():New()
   aZ := oS:FitTransform( aX )
   FOR k := 2 TO 5
      o := HLKMeans():New( k ):Fit( aZ )
      ? "   k =", hb_ntos( k ), " silhouette", Str( HL_Silhouette( aZ, o:aLabels ), 6, 3 )
   NEXT
   o := HLKMeans():New( 3 ):Fit( aZ )
   aG := o:aLabels
   ? "   centers of the 3 groups (original units):"
   FOR EACH a IN oS:Inverse( o:aCenters )
      ? "   ", hb_ntos( a:__enumIndex() ) + ":", "promet", Str( a[ 1 ], 5, 0 ), " racuna", Str( a[ 2 ], 4, 0 ), ;
        " kasni dana", Str( a[ 3 ], 4, 0 ), " reklam.", Str( a[ 4 ], 4, 1 ), "  kupaca", hb_ntos( Count( aG, a:__enumIndex() ) )
   NEXT

   ? ""
   ? "2. Who will pay late? A tree with readable rules"
   r := HL_TrainTestSplit( aX, aLate, 0.25, 7 )
   o := HLTree():New( "class", 3 ):Fit( r[ 1 ], r[ 3 ], aNames )
   ? o:ToText()
   ? "   tree accuracy on new customers:", Str( o:Score( r[ 2 ], r[ 4 ] ), 5, 3 )
   o := HLForest():New( "class", 200 ):Fit( r[ 1 ], r[ 3 ], aNames )
   ? "   forest accuracy on new customers:", Str( o:Score( r[ 2 ], r[ 4 ] ), 5, 3 )
   ? "   importance:"
   FOR nI := 1 TO Len( aNames )
      ?? " ", aNames[ nI ], hb_ntos( Round( o:aImportance[ nI ] * 100, 0 ) ) + "%"
   NEXT
   ? HL_Report( r[ 4 ], o:Predict( r[ 2 ] ) )
   a := o:PredictProba( { { 80, 12, 35, 3, 2 } } )[ 1 ]
   ? "   a new customer (80, 12 invoices, 35 days late, 3 complaints): late with", ;
     hb_ntos( Round( a[ hb_AScan( o:aClasses, "kasni" ) ] * 100, 0 ) ) + "%"

   /* 3. the groups on a picture: 5 columns -> 2 principal components */
   o := HLPCA():New( 2 ):Fit( aZ )
   ? ""
   ? "3. PCA: 2 components keep", hb_ntos( Round( ( o:aRatio[ 1 ] + o:aRatio[ 2 ] ) * 100, 1 ) ) + "% of the differences"
   a := o:Transform( aZ )
   aSer := { { "grupa 1", {} }, { "grupa 2", {} }, { "grupa 3", {} } }
   FOR i := 1 TO Len( a )
      AAdd( aSer[ aG[ i ] ][ 2 ], { a[ i ][ 1 ], a[ i ][ 2 ] } )
   NEXT
   oChart := HPChart():New( "Kupci po grupama (k-means, PCA)", "scatter", NIL, aSer, 640, 420 )
   oChart:cCatTitle := "komponenta 1"
   oChart:cValTitle := "komponenta 2"
   oChart:Serbian()
   oChart:SavePNG( "groups.png" )
   ? "groups.png"

   RETURN

STATIC FUNCTION Count( a, x )

   LOCAL n := 0

   AEval( a, {| v | iif( v == x, n++, NIL ) } )

   RETURN n
