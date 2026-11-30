/* hblearn unit tests; reference values of scikit-learn on the Iris data */

STATIC s_nPass := 0, s_nFail := 0

PROCEDURE Main()

   LOCAL aX, aY, o, a, i, x, y, r, aG, w, p, n, aS, nSum

   /* linear: y = 3 + 2 x1 - x2 exactly */
   aX := {}
   aY := {}
   FOR i := 1 TO 20
      AAdd( aX, { i, ( i * 7 ) % 5 } )
      AAdd( aY, 3 + 2 * i - ( i * 7 ) % 5 )
   NEXT
   o := HLLinear():New():Fit( aX, aY )
   Check( "ols coef", o:aCoef, { 2, -1 } )
   Check( "ols intercept", o:nIntercept, 3 )
   Check( "ols r2", o:Score( aX, aY ), 1 )
   Check( "ols predict", o:Predict( { { 100, 1 } } ), { 202 } )
   /* ridge, one feature: w = Sxy / ( Sxx + alpha ) */
   x := { 1, 2, 3, 4, 5 }
   y := { 2, 4, 5, 4, 5 }
   o := HLLinear():New( 10 ):Fit( x, y )
   Check( "ridge", o:aCoef[ 1 ], 6 / ( 10 + 10 ) )
   Check( "ridge intercept", o:nIntercept, 4 - 0.3 * 3 )

   /* Iris */
   LoadIris( @aX, @aY )
   Check( "iris rows", Len( aX ), 150 )

   /* PCA explained_variance_ratio_ of scikit-learn */
   o := HLPCA():New():Fit( aX )
   Check( "pca ratio", Round4( o:aRatio ), { 0.9246, 0.0531, 0.0171, 0.0052 } )
   Check( "pca variance", Round( o:aVariance[ 1 ], 5 ), 4.22824 )
   a := o:Inverse( o:Transform( aX ) )
   Check( "pca inverse", a[ 77 ], aX[ 77 ] )
   o := HLPCA():New( 2 ):Fit( aX )
   Check( "pca 2", Len( o:Transform( aX )[ 1 ] ), 2 )

   /* k-means: inertia of scikit-learn KMeans( 3 ) */
   o := HLKMeans():New( 3 ):Fit( aX )
   Check( "kmeans inertia", Round( o:nInertia, 3 ), 78.851 )
   Check( "kmeans sizes", ASort( Counts( o:aLabels, 3 ) ), { 38, 50, 62 } )
   Check( "kmeans predict", o:Predict( { aX[ 1 ] } )[ 1 ], o:aLabels[ 1 ] )
   Check( "silhouette", Round( HL_Silhouette( aX, o:aLabels ), 3 ), 0.553 )

   /* tree: the classic first splits */
   o := HLTree():New( "class", 2 ):Fit( aX, aY, { "sepal_l", "sepal_w", "petal_l", "petal_w" } )
   Check( "tree root", { o:aFeatures[ o:aNodes[ 1 ][ 1 ] ], o:aNodes[ 1 ][ 2 ] }, { "petal_l", 2.45 } )
   Check( "tree 2nd", o:aNodes[ o:aNodes[ 1 ][ 4 ] ][ 2 ], 1.75 )
   Check( "tree depth 2", o:Score( aX, aY ), 0.96 )
   Check( "tree leaves", o:Leaves(), 3 )
   ? o:ToText()
   o := HLTree():New():Fit( aX, aY )
   Check( "tree full", o:Score( aX, aY ), 1 )
   Check( "tree proba", o:PredictProba( { aX[ 120 ] } )[ 1 ], { 0, 0, 1 } )
   nSum := 0
   AEval( o:aImportance, {| v | nSum += v } )
   Check( "importance", nSum, 1 )
   Check( "importance petal", o:aImportance[ 3 ] + o:aImportance[ 4 ] > 0.9, .T. )

   /* regression tree: a step */
   o := HLTree():New( "reg" ):Fit( { 1, 2, 3, 4, 5, 6 }, { 10, 10, 10, 20, 20, 20 } )
   Check( "reg tree", o:Predict( { 2.2, 5.5 } ), { 10, 20 } )
   Check( "reg tree thr", o:aNodes[ 1 ][ 2 ], 3.5 )

   /* logistic: the gradient of the penalized loss is 0 at the result */
   o := HLLogistic():New():Fit( aX, aY )
   Check( "logistic iris", o:Score( aX, aY ) >= 0.93, .T. )
   ? "logistic iris accuracy", o:Score( aX, aY )
   x := {}
   y := {}
   FOR i := 1 TO 40
      AAdd( x, { i / 4, ( i * 13 ) % 7 } )
      AAdd( y, iif( i / 4 + ( ( i * 13 ) % 7 ) / 3 + ( i % 3 ) > 7, "da", "ne" ) )
   NEXT
   o := HLLogistic():New( 2 ):Fit( x, y )
   w := o:aCoef[ 1 ]
   aG := { 0, 0, 0 }
   FOR i := 1 TO 40
      p := 1 / ( 1 + Exp( -( w[ 1 ] + w[ 2 ] * x[ i ][ 1 ] + w[ 3 ] * x[ i ][ 2 ] ) ) )
      r := p - iif( y[ i ] == "ne", 1, 0 )
      aG[ 1 ] += r
      aG[ 2 ] += r * x[ i ][ 1 ]
      aG[ 3 ] += r * x[ i ][ 2 ]
   NEXT
   aG[ 2 ] += w[ 2 ] / 2
   aG[ 3 ] += w[ 3 ] / 2
   Check( "logistic classes", o:aClasses, { "da", "ne" } )
   Check( "logistic gradient", Round4( aG ), { 0, 0, 0 } )
   a := o:PredictProba( x )
   Check( "logistic proba", Round( a[ 5 ][ 1 ] + a[ 5 ][ 2 ], 10 ), 1 )

   /* forest */
   r := HL_TrainTestSplit( aX, aY, 0.3, 42 )
   Check( "split", { Len( r[ 1 ] ), Len( r[ 2 ] ), Len( r[ 3 ] ), Len( r[ 4 ] ) }, { 105, 45, 105, 45 } )
   o := HLForest():New( "class", 50 ):Fit( r[ 1 ], r[ 3 ] )
   ? "forest test accuracy", o:Score( r[ 2 ], r[ 4 ] )
   Check( "forest", o:Score( r[ 2 ], r[ 4 ] ) >= 0.9, .T. )
   o := HLForest():New( "reg", 30 ):Fit( { 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 1, 1, 9, 9, 9, 9 } )
   Check( "forest reg", o:Predict( { 1, 8 } )[ 1 ] < 3 .AND. o:Predict( { 1, 8 } )[ 2 ] > 7, .T. )

   /* metrics, cross validation, one hot, scaler */
   Check( "accuracy", HL_Accuracy( { "a", "b", "a" }, { "a", "a", "a" } ), 2 / 3 )
   Check( "confusion", HL_Confusion( { "a", "b", "a" }, { "a", "a", "b" } ), { { "a", "b" }, { { 1, 1 }, { 1, 0 } } } )
   Check( "r2", HL_R2( { 1, 2, 3 }, { 1, 2, 4 } ), 0.5 )
   Check( "mae rmse", { HL_MAE( { 1, 2 }, { 2, 4 } ), HL_RMSE( { 1, 2 }, { 2, 4 } ) }, { 1.5, Sqrt( 2.5 ) } )
   a := HL_CrossVal( {|| HLTree():New( "class", 3 ) }, aX, aY, 5 )
   Check( "crossval", Len( a ), 5 )
   n := 0
   AEval( a, {| v | n += v / 5 } )
   ? "tree crossval", n
   Check( "crossval mean", n > 0.9, .T. )
   Check( "onehot", HL_OneHot( { "b", "a", "b" }, "c_" ), { { "c_a", "c_b" }, { { 0, 1 }, { 1, 0 }, { 0, 1 } } } )
   o := HLScaler():New()
   aS := o:FitTransform( { { 1, 10 }, { 3, 10 } } )
   Check( "scaler", aS, { { -1, 0 }, { 1, 0 } } )
   Check( "scaler inverse", o:Inverse( aS ), { { 1, 10 }, { 3, 10 } } )
   ? HL_Report( aY, HLTree():New( "class", 2 ):Fit( aX, aY ):Predict( aX ) )

   ? "passed:", hb_ntos( s_nPass ), " failed:", hb_ntos( s_nFail )
   ErrorLevel( iif( s_nFail == 0, 0, 1 ) )

   RETURN

STATIC PROCEDURE LoadIris( aX, aY )

   LOCAL c, a

   aX := {}
   aY := {}
   FOR EACH c IN hb_ATokens( StrTran( hb_MemoRead( "iris.csv" ), Chr( 13 ) ), Chr( 10 ) )
      IF ! Empty( c )
         a := hb_ATokens( c, "," )
         AAdd( aX, { Val( a[ 1 ] ), Val( a[ 2 ] ), Val( a[ 3 ] ), Val( a[ 4 ] ) } )
         AAdd( aY, SubStr( a[ 5 ], 6 ) )
      ENDIF
   NEXT

   RETURN

STATIC FUNCTION Counts( a, n )

   LOCAL c := AFill( Array( n ), 0 )

   AEval( a, {| v | c[ v ]++ } )

   RETURN c

STATIC FUNCTION Round4( a )

   LOCAL b := {}, x

   FOR EACH x IN a
      AAdd( b, Round( x, 4 ) )
   NEXT

   RETURN b

STATIC PROCEDURE Check( cName, xGot, xExp )

   IF Same( xGot, xExp )
      s_nPass++
   ELSE
      s_nFail++
      ? "FAIL", cName, "got:", hb_ValToExp( xGot ), "expected:", hb_ValToExp( xExp )
   ENDIF

   RETURN

STATIC FUNCTION Same( a, b )

   LOCAL i

   IF HB_ISNUMERIC( a ) .AND. HB_ISNUMERIC( b )
      RETURN Abs( a - b ) <= 0.000001 * Max( 1, Abs( b ) )
   ENDIF
   IF HB_ISARRAY( a ) .AND. HB_ISARRAY( b )
      IF Len( a ) != Len( b )
         RETURN .F.
      ENDIF
      FOR i := 1 TO Len( a )
         IF ! Same( a[ i ], b[ i ] )
            RETURN .F.
         ENDIF
      NEXT
      RETURN .T.
   ENDIF

   RETURN ValType( a ) == ValType( b ) .AND. a == b
